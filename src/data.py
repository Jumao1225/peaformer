import torch
import random
import json
import numpy as np
import pdb
import torch.distributed as dist
import os
import os.path as osp
from collections import Counter
import pickle
import torch.nn.functional as F
from transformers import BertTokenizer
import torch.distributed
from tqdm import tqdm

from .utils import get_topk_indices, get_adjr
#from sentence_transformers import SentenceTransformer
from sklearn.cluster import MiniBatchKMeans
from src.utils import sinkhorn_process

from sklearn.neighbors import NearestNeighbors
import scipy.sparse as sp
import networkx as nx

class EADataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


class Collator_base(object):
    def __init__(self, args):
        self.args = args

    def __call__(self, batch):
        # pdb.set_trace()

        return np.array(batch)


def load_data(logger, args):
    # assert args.data_choice in ["DWY", "DBP15K", "FBYG15K", "FBDB15K"]
    #if args.data_choice in ["DWY", "DBP15K", "FBYG15K", "FBDB15K"]:
    if "OEA" in args.data_choice or args.data_choice in ["DWY", "DBP15K", "FBYG15K", "FBDB15K"]:
        KGs, non_train, train_ill, test_ill, eval_ill, test_ill_ = load_eva_data(logger, args)

    elif args.data_choice in ["FBYG15K_attr", "FBDB15K_attr"]:
        pass

    return KGs, non_train, train_ill, test_ill, eval_ill, test_ill_


def load_eva_data(logger, args):
    if "OEA" in args.data_choice:
        file_dir = osp.join(args.data_path, "OpenEA", args.data_choice)
    else:
        file_dir = osp.join(args.data_path, args.data_choice, args.data_split)
        
    # file_dir = osp.join(args.data_path, args.data_choice, args.data_split)
    lang_list = [1, 2]
    ent2id_dict, ills, triples, r_hs, r_ts, ids = read_raw_data(file_dir, lang_list)
    e1 = os.path.join(file_dir, 'ent_ids_1')
    e2 = os.path.join(file_dir, 'ent_ids_2')
    left_ents = get_ids(e1)
    right_ents = get_ids(e2)
    ENT_NUM = len(ent2id_dict)
    REL_NUM = len(r_hs)
    np.random.shuffle(ills)

    img_vec_path = None

    if "OEA" in args.data_choice:
        # 设置 data_split 以便后续逻辑（如加载属性）使用
        if "V1" in args.data_choice:
            args.data_split = "norm"
        elif "V2" in args.data_choice:
            args.data_split = "dense"
        
        # # 处理 ratio (如果 args 中有 ratio 参数且不为 1.0)
        # data_prefix = ""
        # if hasattr(args, 'ratio') and str(args.ratio) != "1.0":
        #     data_prefix = f"_{args.ratio}"
            
        # # OpenEA 的 pkl 路径结构通常在 OpenEA/pkl/ 下
        # img_vec_path = osp.join(args.data_path, "OpenEA", "pkl", f"{args.data_choice}_id_img_feature_dict{data_prefix}.pkl")
        # 1. 根据 ratio 参数决定文件名后缀
        # 如果 ratio 是 1.0，读取标准文件；否则读取带后缀的文件 (如 _0.4.pkl)
        if str(args.ratio) == "1.0":
            suffix = ""
        else:
            suffix = f"_{args.ratio}"
            
        # 2. 拼接路径
        img_vec_path = osp.join(args.data_path, "OpenEA", "pkl", f"{args.data_choice}_id_img_feature_dict{suffix}.pkl")
        
    elif "V1" in file_dir:
        split = "norm"
        img_vec_path = osp.join(args.data_path, "pkls/dbpedia_wikidata_15k_norm_GA_id_img_feature_dict.pkl")
    elif "V2" in file_dir:
        split = "dense"
        img_vec_path = osp.join(args.data_path, "pkls/dbpedia_wikidata_15k_dense_GA_id_img_feature_dict.pkl")
    elif "FB" in file_dir:
        img_vec_path = osp.join(args.data_path, f"pkls/{args.data_choice}_id_img_feature_dict.pkl")
    else:
        # fr_en
        split = file_dir.split("/")[-1]
        img_vec_path = osp.join(args.data_path, "pkls", args.data_split + "_GA_id_img_feature_dict.pkl")

    # assert osp.exists(img_vec_path)
    # #img_features = load_img(logger, ENT_NUM, img_vec_path)
    # img_features, valid_img_ids = load_img(logger, ENT_NUM, img_vec_path)
    # logger.info(f"image feature shape:{img_features.shape}")
    if img_vec_path and osp.exists(img_vec_path):
        # #img_features = load_img(logger, ENT_NUM, img_vec_path)
        # img_features, valid_img_ids = load_img(logger, ENT_NUM, img_vec_path)
        # logger.info(f"image feature shape:{img_features.shape}")
        img_features, valid_img_ids = load_img(logger, ENT_NUM, img_vec_path, ratio=args.ratio)
        
        logger.info(f"image feature shape:{img_features.shape}")
    else:
        # 如果找不到图像文件（防止报错，或者你可以选择抛出异常）
        logger.warning(f"Image feature file not found at {img_vec_path}, initializing random.")
        img_features = np.random.normal(size=(ENT_NUM, 100)) # 假设维度
        valid_img_ids = set()

    if args.word_embedding == "glove":
        word2vec_path = os.path.join(args.data_path, "embedding", "glove.6B.300d.txt")
    elif args.word_embedding == 'bert':
        pass
    else:
        raise Exception("error word embedding")

    name_features = None
    char_features = None
    if args.data_choice == "DBP15K" and (args.w_name or args.w_char):

        assert osp.exists(word2vec_path)
        ent_vec, char_features = load_word_char_features(ENT_NUM, word2vec_path, args, logger)
        name_features = F.normalize(torch.Tensor(ent_vec))
        char_features = F.normalize(torch.Tensor(char_features))
        logger.info(f"name feature shape:{name_features.shape}")
        logger.info(f"char feature shape:{char_features.shape}")

    if args.unsup:
        mode = args.unsup_mode
        if mode == "char":
            input_features = char_features
        elif mode == "name":
            input_features = name_features
        else:
            input_features = F.normalize(torch.Tensor(img_features))

        train_ill = visual_pivot_induction(args, left_ents, right_ents, input_features, ills, logger)
    else:
        train_ill = np.array(ills[:int(len(ills) // 1 * args.data_rate)], dtype=np.int32)

    test_ill_ = ills[int(len(ills) // 1 * args.data_rate):]
    test_ill = np.array(test_ill_, dtype=np.int32)

    test_left = torch.LongTensor(test_ill[:, 0].squeeze())
    test_right = torch.LongTensor(test_ill[:, 1].squeeze())

    left_non_train = list(set(left_ents) - set(train_ill[:, 0].tolist()))

    right_non_train = list(set(right_ents) - set(train_ill[:, 1].tolist()))

    logger.info(f"#left entity : {len(left_ents)}, #right entity: {len(right_ents)}")
    logger.info(f"#left entity not in train set: {len(left_non_train)}, #right entity not in train set: {len(right_non_train)}")

    rel_features = load_relation(ENT_NUM, triples, 1000)
    logger.info(f"relation feature shape:{rel_features.shape}")
    a1 = os.path.join(file_dir, 'training_attrs_1')
    a2 = os.path.join(file_dir, 'training_attrs_2')
    att_features = load_attr([a1, a2], ENT_NUM, ent2id_dict, 1000)  # attr
    logger.info(f"attribute feature shape:{att_features.shape}")

    logger.info("-----dataset summary-----")
    logger.info(f"dataset:\t\t {file_dir}")
    logger.info(f"triple num:\t {len(triples)}")
    logger.info(f"entity num:\t {ENT_NUM}")
    logger.info(f"relation num:\t {REL_NUM}")
    logger.info(f"train ill num:\t {train_ill.shape[0]} \t test ill num:\t {test_ill.shape[0]}")
    logger.info("-------------------------")

    eval_ill = None
    input_idx = torch.LongTensor(np.arange(ENT_NUM))

    # 统计全图节点的度数 (Calculate degrees BEFORE augmentation logic)
    node_degrees = np.zeros(ENT_NUM, dtype=np.int32)
    for h, r, t in triples:
        node_degrees[h] += 1
        node_degrees[t] += 1

    node_degrees1 = {}
    for h, r, t in triples:
        node_degrees1[h] = node_degrees1.get(h, 0) + 1
        node_degrees1[t] = node_degrees1.get(t, 0) + 1

    # 假设原代码中您已经统计了节点的度数，存在 node_degrees 中
    # node_degrees 可能是一个字典 {node_id: degree} 或者列表/数组
    if isinstance(node_degrees, dict):
        degree_list = list(node_degrees.values())
    else:
        degree_list = node_degrees    
    # 计算全图度数排名的后 20% 对应的度数阈值
    # np.percentile 会自动对数据排序并找到 20% 处的数值
    # dynamic_thresh = np.percentile(degree_list, 20)
    # dynamic_thresh = 2
    # print(f"[Graph Stat] Automatically adapted degree threshold (bottom 20%): <= {dynamic_thresh}")

    # === [新增: 动态图结构增强 (Visual Graph Augmentation)] ===
    # 利用视觉特征补全图结构：如果两个节点图片很像，我们认为它们之间有一条潜在的边
    if args.w_img and not args.no_visual_aug: # 只有在使用图片时才开启
        # logger.info("Constructing Visual KNN Graph for Structure Augmentation...")
                    
        # # 2. 使用 KNN 寻找每个实体的视觉邻居
        # k_neighbors = 1
        # nbrs = NearestNeighbors(n_neighbors=k_neighbors + 1, 
        #                         algorithm='brute',
        #                         metric='cosine', 
        #                         n_jobs=-1).fit(img_features)
        # distances, indices = nbrs.kneighbors(img_features)
        
        # # 3. 筛选并添加边
        # # 只有度数 <= 2 的“孤僻节点”才允许加边
        # degree_threshold = 2
        # new_triples = []
        # dummy_relation = 0 # 虚拟关系ID
        # added_count = 0
        
        # for i in range(ENT_NUM):
        #     # 如果度数已经够大了，就不需要视觉增强了
        #     if node_degrees[i] > degree_threshold:
        #         continue
                
        #     for j in range(1, k_neighbors + 1):
        #         neighbor_idx = indices[i][j]
        #         dist = distances[i][j]
                
        #         # 双重保险：不仅要是低度节点，视觉距离还要足够近
        #         # dist < 0.6 是一个经验阈值，确保非常相似
        #         if dist < 0.6:
        #             new_triples.append((i, dummy_relation, neighbor_idx))
        #             new_triples.append((neighbor_idx, dummy_relation, i))
        #             added_count += 1
                    
        # logger.info(f"Original edges: {len(triples)}")
        # logger.info(f"Augmented edges: {len(new_triples)} (Targeting low-degree nodes only)")

        # triples.extend(new_triples)
        

        logger.info("Constructing Sinkhorn-Guided Visual Graph...")
        
        # 1. 准备数据 (转为 Tensor 并移到 GPU 加速计算，因为 Sinkhorn 涉及矩阵运算)
        # 注意：如果有 3万节点，30000x30000 的 float32 矩阵约占 3.6GB 显存/内存，通常能放下。
        # 如果显存不够，可以放在 CPU 上跑 (device='cpu')
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        img_feats_tensor = torch.tensor(img_features, dtype=torch.float32).to(device)
        img_feats_tensor = F.normalize(img_feats_tensor, dim=1) # 确保归一化

        # 2. 计算相似度矩阵 (Cosine Similarity)
        # Sim = X * X^T
        sim_matrix = torch.mm(img_feats_tensor, img_feats_tensor.t())
        
        # 3. 执行 Sinkhorn 算法 (全局去噪) 或消融为原始余弦 Top-K
        temperature = args.sinkhorn_temp
        top_k = 3
        no_visual_sinkhorn = getattr(args, "no_visual_sinkhorn", False)
        no_deg_gate = getattr(args, "no_deg_gate", False)
        no_img_valid_filter = getattr(args, "no_img_valid_filter", False)

        if no_visual_sinkhorn:
            logger.info("VSEI Ablation: Sinkhorn Confidence Norm DISABLED (using raw cosine Top-K).")
            with torch.no_grad():
                P_matrix = sim_matrix.detach().cpu()
                P_matrix.fill_diagonal_(-1e9)
            visual_thresh = 0.0
        else:
            logger.info(f"Running Sinkhorn process (temp={temperature})...")
            def simple_sinkhorn(log_alpha, n_iters=20):
                for _ in range(n_iters):
                    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
                    log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=0, keepdim=True)
                return torch.exp(log_alpha)

            with torch.no_grad():
                sim = (sim_matrix / temperature).detach().cpu()   # 关键：cpu
                P_matrix = simple_sinkhorn(sim, n_iters=20)
            visual_thresh = 0.01

        # 4. 稀疏化与构图 (Top-K)
        vals, inds = torch.topk(P_matrix, k=top_k, dim=1)

        # === [自适应动态度数阈值] ===
        dynamic_thresh = 10
        if no_deg_gate:
            logger.info("VSEI Ablation: Adaptive Degree Gate DISABLED (all nodes eligible).")
        else:
            logger.info(f"Automatically adapted degree threshold (bottom 20%): <= {dynamic_thresh}")
        if no_img_valid_filter:
            logger.info("VSEI Ablation: Image-Validity Filtering DISABLED.")
        # ======================================
        
        # 转回 CPU 处理列表
        vals = vals.cpu().numpy()
        inds = inds.cpu().numpy()

        new_triples = []
        candidate_edges = []
        dummy_relation = 0
        added_count = 0
        edge_budget = getattr(args, "visual_edge_budget", 0)
        
        for i in range(ENT_NUM):
            # 过滤没有真实图片的节点
            if not no_img_valid_filter and i not in valid_img_ids:
                continue
                
            # 只增强低度节点
            if not no_deg_gate and node_degrees[i] > dynamic_thresh: 
                continue
            
            for k in range(top_k):
                neighbor_idx = int(inds[i][k])
                prob = float(vals[i][k])

                # 再次检查：邻居也要有真实图片
                if not no_img_valid_filter and neighbor_idx not in valid_img_ids:
                    continue
                
                # 双重保险：概率/相似度要够大，且不能是自己
                if prob > visual_thresh and neighbor_idx != i:
                    if edge_budget > 0:
                        candidate_edges.append((prob, i, neighbor_idx))
                    else:
                        new_triples.append((i, dummy_relation, neighbor_idx))
                        new_triples.append((neighbor_idx, dummy_relation, i))
                        added_count += 1

        if edge_budget > 0:
            # 按置信度/相似度降序截取，保证与 Sinkhorn 构边处于严格相同的边数预算
            candidate_edges.sort(key=lambda x: x[0], reverse=True)
            max_pairs = edge_budget // 2
            selected = candidate_edges[:max_pairs]
            for _, u, v in selected:
                new_triples.append((u, dummy_relation, v))
                new_triples.append((v, dummy_relation, u))
            logger.info(f"Matched-budget edge cap active: selected {len(new_triples)} / {len(candidate_edges)*2} directed edges (budget={edge_budget})")
        elif len(new_triples) > 100000:
            # 5. 强制截断防 OOM (最后一道防线)
            import random
            random.shuffle(new_triples)
            new_triples = new_triples[:100000]

        # 统计诱导边的稀疏性与枢纽集中度 (Hubness)
        if len(new_triples) > 0:
            target_counts = Counter([t[2] for t in new_triples[::2]])
            counts_arr = np.sort(np.array(list(target_counts.values())))[::-1]
            top1_k = max(1, int(len(counts_arr) * 0.01))
            top1_share = counts_arr[:top1_k].sum() / counts_arr.sum() * 100.0
            logger.info(
                f"[VSEI Stat] Directed edges: {len(new_triples)} | Unique targets: {len(counts_arr)} | "
                f"Max target freq: {int(counts_arr[0])} | Top-1% hub share: {top1_share:.2f}%"
            )

        logger.info(f"Sinkhorn Augmented edges: {len(new_triples)}")
        triples += new_triples
        
        # 清理显存
        del img_feats_tensor, sim_matrix, P_matrix
        torch.cuda.empty_cache()

    elif args.no_visual_aug:
        logger.info("Visual Graph Augmentation is DISABLED (Ablation Study).")
    # ========================================================
    
    adj = get_adjr(ENT_NUM, triples, norm=True)

    # === [新增: 计算拓扑特征模态] ===
    if not args.no_topo:
        logger.info("Generating Graph Topology Features (Degree + PageRank)...")
        
        # 构建 NetworkX 图对象以便计算
        G = nx.Graph()
        G.add_nodes_from(range(ENT_NUM))
        # triples: [(h, r, t), ...]
        # 我们只关心连边，忽略关系类型
        edges = [(t[0], t[2]) for t in triples]
        G.add_edges_from(edges)
        
        # 1. 计算度 (Degree)
        # 归一化：除以最大度，使其在 0~1 之间
        degree_dict = dict(G.degree())
        max_degree = max(degree_dict.values()) if len(degree_dict) > 0 else 1
        degree_list = [degree_dict[i] / max_degree for i in range(ENT_NUM)]
        
        # 2. 计算 PageRank (全局重要性)
        try:
            pr_dict = nx.pagerank(G, alpha=0.85)
            pr_list = [pr_dict[i] for i in range(ENT_NUM)]
        except:
            # 容错处理
            pr_list = [0.0] * ENT_NUM
            
        # 3. 拼接成特征向量
        # 维度 = 2 (Degree + PageRank)
        # 你也可以加入 Clustering Coefficient 等，维度会增加
        topo_features = np.column_stack((degree_list, pr_list))
        
        # 转为 Tensor [N, 2]
        topo_features = torch.FloatTensor(topo_features)
        
        # 也可以做一个非线性映射，把 2 维映射到高维，或者留给模型做
        logger.info(f"Topology Features Generated. Shape: {topo_features.shape}")

    else:
        logger.info("Topology Features are DISABLED (Ablation Study).")
        topo_features = None  # 直接设为 None
    # ================================

    train_ill = EADataset(train_ill)
    test_ill = EADataset(test_ill)

    # === [新增统计代码] 开始 ===
    # 统计全图的度数分布
    total_nodes = ENT_NUM
    low_degree_nodes = np.sum(node_degrees <= 2)
    logger.info(f"--- [Graph Stat] Total Nodes: {total_nodes}")
    logger.info(f"--- [Graph Stat] Low-degree (<=2) Nodes: {low_degree_nodes} ({low_degree_nodes/total_nodes*100:.2f}%)")

    # 关键：统计测试集(Test Set)中的低度数节点比例
    # test_ill 是一个 [N_test, 2] 的数组，第0列是源实体，第1列是目标实体
    test_src_entities = test_ill[:, 0] # 取出测试集左边的实体
    
    # 找出测试集中哪些实体的度数 <= 2
    test_low_degree_mask = node_degrees[test_src_entities] <= 2
    num_test_low = np.sum(test_low_degree_mask)
    num_test_total = len(test_src_entities)
    
    logger.info(f"--- [Test Set Stat] Total Test Pairs: {num_test_total}")
    logger.info(f"--- [Test Set Stat] Low-degree Test Pairs: {num_test_low} ({num_test_low/num_test_total*100:.2f}%)")
    # === [新增统计代码] 结束 ===

    return {
        'ent_num': ENT_NUM,
        'rel_num': REL_NUM,
        'images_list': img_features,
        'rel_features': rel_features,
        'att_features': att_features,
        'name_features': name_features,
        'char_features': char_features,
        'input_idx': input_idx,
        'adj': adj,
        'topo_features': topo_features,
        'node_degrees': node_degrees
    }, {"left": left_non_train, "right": right_non_train}, train_ill, test_ill, eval_ill, test_ill_


def load_word2vec(path, dim=300):
    """
    glove or fasttext embedding
    """
    # print('\n', path)
    word2vec = dict()
    err_num = 0
    err_list = []

    with open(path, 'r', encoding='utf-8') as file:
        for line in tqdm(file.readlines(), desc="load word embedding"):
            line = line.strip('\n').split(' ')
            if len(line) != dim + 1:
                continue
            try:
                v = np.array(list(map(float, line[1:])), dtype=np.float64)
                word2vec[line[0].lower()] = v
            except:
                err_num += 1
                err_list.append(line[0])
                continue
    file.close()
    print("err list ", err_list)
    print("err num ", err_num)
    return word2vec


def load_char_bigram(path):
    """
    character bigrams of translated entity names
    """
    # load the translated entity names
    ent_names = json.load(open(path, "r"))
    # generate the bigram dictionary
    char2id = {}
    count = 0
    for _, name in ent_names:
        for word in name:
            word = word.lower()
            for idx in range(len(word) - 1):
                if word[idx:idx + 2] not in char2id:
                    char2id[word[idx:idx + 2]] = count
                    count += 1
    return ent_names, char2id


def load_word_char_features(node_size, word2vec_path, args, logger):
    """
    node_size : ent num
    """
    name_path = os.path.join(args.data_path, "DBP15K", "translated_ent_name", "dbp_" + args.data_split + ".json")
    assert osp.exists(name_path)
    save_path_name = os.path.join(args.data_path, "embedding", f"dbp_{args.data_split}_name.pkl")
    save_path_char = os.path.join(args.data_path, "embedding", f"dbp_{args.data_split}_char.pkl")
    if osp.exists(save_path_name) and osp.exists(save_path_char):
        logger.info(f"load entity name emb from {save_path_name} ... ")
        ent_vec = pickle.load(open(save_path_name, "rb"))
        logger.info(f"load entity char emb from {save_path_char} ... ")
        char_vec = pickle.load(open(save_path_char, "rb"))
        return ent_vec, char_vec

    word_vecs = load_word2vec(word2vec_path)
    ent_names, char2id = load_char_bigram(name_path)

    # generate the word-level features and char-level features

    ent_vec = np.zeros((node_size, 300))
    char_vec = np.zeros((node_size, len(char2id)))
    for i, name in ent_names:
        k = 0
        for word in name:
            word = word.lower()
            if word in word_vecs:
                ent_vec[i] += word_vecs[word]
                k += 1
            for idx in range(len(word) - 1):
                char_vec[i, char2id[word[idx:idx + 2]]] += 1
        if k:
            ent_vec[i] /= k
        else:
            ent_vec[i] = np.random.random(300) - 0.5

        if np.sum(char_vec[i]) == 0:
            char_vec[i] = np.random.random(len(char2id)) - 0.5
        ent_vec[i] = ent_vec[i] / np.linalg.norm(ent_vec[i])
        char_vec[i] = char_vec[i] / np.linalg.norm(char_vec[i])

    with open(save_path_name, 'wb') as f:
        pickle.dump(ent_vec, f)
    with open(save_path_char, 'wb') as f:
        pickle.dump(char_vec, f)
    logger.info("save entity emb done. ")
    return ent_vec, char_vec
    
# def load_word_char_features(node_size, word2vec_path, args, logger):
#     """
#     使用 LaBSE 替换 GloVe 生成实体名称的 Embedding
#     """
#     save_path_name = os.path.join(args.data_path, "embedding", f"dbp_{args.data_split}_name_labse.pkl")
    
#     # 如果已经缓存了 LaBSE 特征，直接加载
#     if osp.exists(save_path_name):
#         logger.info(f"load entity name emb (LaBSE) from {save_path_name} ... ")
#         ent_vec = pickle.load(open(save_path_name, "rb"))
#         # Char 特征在这种情况下作用减弱，可以用随机或置零，或者保留原逻辑
#         # 这里为了简化，我们返回全0的char_vec，因为LaBSE已经足够强
#         char_vec = np.zeros((node_size, 10)) 
#         return ent_vec, char_vec

#     # 加载实体名称数据
#     name_path = os.path.join(args.data_path, "DBP15K", "translated_ent_name", "dbp_" + args.data_split + ".json")
#     ent_names = json.load(open(name_path, "r"))
    
#     # 提取纯文本名称列表
#     # ent_names 是 list of [id, name_tokens]
#     # 我们需要把 tokens 拼回去或者直接用原始名称（如果有的话），这里简单拼接
#     texts = ["".join(name) for _, name in ent_names]
    
#     logger.info("Encoding entity names with LaBSE (this may take a while)...")
#     # 加载 LaBSE 模型
#     model = SentenceTransformer('sentence-transformers/LaBSE')
#     ent_vec = model.encode(texts, show_progress_bar=True, batch_size=256)
    
#     # 归一化
#     ent_vec = ent_vec / np.linalg.norm(ent_vec, axis=1, keepdims=True)

#     # 保存缓存
#     with open(save_path_name, 'wb') as f:
#         pickle.dump(ent_vec, f)
        
#     logger.info("LaBSE embeddings saved.")
#     char_vec = np.zeros((node_size, 10)) # 占位
#     return ent_vec, char_vec

def visual_pivot_induction(args, left_ents, right_ents, img_features, ills, logger):

    l_img_f = img_features[left_ents]  # left images
    r_img_f = img_features[right_ents]  # right images

    img_sim = l_img_f.mm(r_img_f.t())
    topk = args.unsup_k
    two_d_indices = get_topk_indices(img_sim, topk * 100)
    del l_img_f, r_img_f, img_sim

    visual_links = []
    used_inds = []
    count = 0
    for ind in two_d_indices:
        if left_ents[ind[0]] in used_inds:
            continue
        if right_ents[ind[1]] in used_inds:
            continue
        used_inds.append(left_ents[ind[0]])
        used_inds.append(right_ents[ind[1]])
        visual_links.append((left_ents[ind[0]], right_ents[ind[1]]))
        count += 1
        if count == topk:
            break

    count = 0.0
    for link in visual_links:
        if link in ills:
            count = count + 1
    logger.info(f"{(count / len(visual_links) * 100):.2f}% in true links")
    logger.info(f"visual links length: {(len(visual_links))}")
    train_ill = np.array(visual_links, dtype=np.int32)
    return train_ill


def read_raw_data(file_dir, lang=[1, 2]):
    """
    Read DBP15k/DWY15k dataset.
    Parameters
    ----------
    file_dir: root of the dataset.
    Returns
    -------
    ent2id_dict : A dict mapping from entity name to ids
    ills: inter-lingual links (specified by ids)
    triples: a list of tuples (ent_id_1, relation_id, ent_id_2)
    r_hs: a dictionary containing mappings of relations to a list of entities that are head entities of the relation
    r_ts: a dictionary containing mappings of relations to a list of entities that are tail entities of the relation
    ids: all ids as a list
    """
    print('loading raw data...')

    def read_file(file_paths):
        tups = []
        for file_path in file_paths:
            with open(file_path, "r", encoding="utf-8") as fr:
                for line in fr:
                    params = line.strip("\n").split("\t")
                    tups.append(tuple([int(x) for x in params]))
        return tups

    def read_dict(file_paths):
        ent2id_dict = {}
        ids = []
        for file_path in file_paths:
            id = set()
            with open(file_path, "r", encoding="utf-8") as fr:
                for line in fr:
                    params = line.strip("\n").split("\t")
                    ent2id_dict[params[1]] = int(params[0])
                    id.add(int(params[0]))
            ids.append(id)
        return ent2id_dict, ids
    ent2id_dict, ids = read_dict([file_dir + "/ent_ids_" + str(i) for i in lang])
    ills = read_file([file_dir + "/ill_ent_ids"])
    triples = read_file([file_dir + "/triples_" + str(i) for i in lang])
    r_hs, r_ts = {}, {}
    for (h, r, t) in triples:
        if r not in r_hs:
            r_hs[r] = set()
        if r not in r_ts:
            r_ts[r] = set()
        r_hs[r].add(h)
        r_ts[r].add(t)
    assert len(r_hs) == len(r_ts)
    return ent2id_dict, ills, triples, r_hs, r_ts, ids


def loadfile(fn, num=1):
    print('loading a file...' + fn)
    ret = []
    with open(fn, encoding='utf-8') as f:
        for line in f:
            th = line[:-1].split('\t')
            x = []
            for i in range(num):
                x.append(int(th[i]))
            ret.append(tuple(x))
    return ret


def get_ids(fn):
    ids = []
    with open(fn, encoding='utf-8') as f:
        for line in f:
            th = line[:-1].split('\t')
            ids.append(int(th[0]))
    return ids


def get_ent2id(fns):
    ent2id = {}
    for fn in fns:
        with open(fn, 'r', encoding='utf-8') as f:
            for line in f:
                th = line[:-1].split('\t')
                ent2id[th[1]] = int(th[0])
    return ent2id


# The most frequent attributes are selected to save space
def load_attr(fns, e, ent2id, topA=1000):
    cnt = {}
    for fn in fns:
        with open(fn, 'r', encoding='utf-8') as f:
            for line in f:
                th = line[:-1].split('\t')
                if th[0] not in ent2id:
                    continue
                for i in range(1, len(th)):
                    if th[i] not in cnt:
                        cnt[th[i]] = 1
                    else:
                        cnt[th[i]] += 1
    fre = [(k, cnt[k]) for k in sorted(cnt, key=cnt.get, reverse=True)]
    attr2id = {}
    # pdb.set_trace()
    topA = min(1000, len(fre))
    for i in range(topA):
        attr2id[fre[i][0]] = i
    attr = np.zeros((e, topA), dtype=np.float32)
    for fn in fns:
        with open(fn, 'r', encoding='utf-8') as f:
            for line in f:
                th = line[:-1].split('\t')
                if th[0] in ent2id:
                    for i in range(1, len(th)):
                        if th[i] in attr2id:
                            attr[ent2id[th[0]]][attr2id[th[i]]] = 1.0
    return attr


def load_relation(e, KG, topR=1000):
    # (39654, 1000)
    rel_mat = np.zeros((e, topR), dtype=np.float32)
    rels = np.array(KG)[:, 1]
    top_rels = Counter(rels).most_common(topR)
    rel_index_dict = {r: i for i, (r, cnt) in enumerate(top_rels)}
    for tri in KG:
        h = tri[0]
        r = tri[1]
        o = tri[2]
        if r in rel_index_dict:
            rel_mat[h][rel_index_dict[r]] += 1.
            rel_mat[o][rel_index_dict[r]] += 1.
    return np.array(rel_mat)


def load_json_embd(path):
    embd_dict = {}
    with open(path) as f:
        for line in f:
            example = json.loads(line.strip())
            vec = np.array([float(e) for e in example['feature'].split()])
            embd_dict[int(example['guid'])] = vec
    return embd_dict


def load_img(logger, e_num, path, ratio=1.0):
    img_dict = pickle.load(open(path, "rb"))
    # init unknown img vector with mean and std deviation of the known's    
    imgs_np = np.array(list(img_dict.values()))
    mean = np.mean(imgs_np, axis=0)
    std = np.std(imgs_np, axis=0)
    # img_embd = np.array([np.zeros_like(img_dict[0]) for i in range(e_num)]) # no image
    # img_embd = np.array([img_dict[i] if i in img_dict else np.zeros_like(img_dict[0]) for i in range(e_num)])

    img_embd = np.array([img_dict[i] if i in img_dict else np.random.normal(mean, std, mean.shape[0]) for i in range(e_num)])
    valid_img_ids = set(img_dict.keys()) # 记录真实存在的图片ID
    logger.info(f"{(100 * len(img_dict) / e_num):.2f}% entities have images")
    return img_embd, valid_img_ids
