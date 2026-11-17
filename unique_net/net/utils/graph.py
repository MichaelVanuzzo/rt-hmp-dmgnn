import numpy as np

class Graph():
    def __init__(self, layout='cmu', max_hop=1, dilation=1):
        self.max_hop = max_hop
        self.dilation = dilation
        self.get_edge(layout)
        self.hop_dis = self.get_hop_distance(self.num_node, self.edge, max_hop=max_hop)

    def get_edge(self, layout):
        raise NotImplementedError("Define this method in the subclass")

    def get_adjacency(self, strategy):
        valid_hop = range(0, self.max_hop + 1, self.dilation)
        adjacency = np.zeros((self.num_node, self.num_node))
        for hop in valid_hop:
            adjacency[self.hop_dis == hop] = 1
        normalize_adjacency = self.normalize_digraph(adjacency)

        if strategy == 'uniform':
            A = np.zeros((1, self.num_node, self.num_node))
            A[0] = normalize_adjacency
            return A
        elif strategy == 'distance':
            A = np.zeros((len(valid_hop), self.num_node, self.num_node))
            for i, hop in enumerate(valid_hop):
                A[i][self.hop_dis == hop] = normalize_adjacency[self.hop_dis == hop]
            return A
        elif strategy == 'spatial':
            A = []
            for hop in valid_hop:
                a_root = np.zeros((self.num_node, self.num_node))
                a_close = np.zeros((self.num_node, self.num_node))
                a_further = np.zeros((self.num_node, self.num_node))
                for i in range(self.num_node):
                    for j in range(self.num_node):
                        if self.hop_dis[j, i] == hop:
                            if self.hop_dis[j, self.center] == self.hop_dis[i, self.center]:
                                a_root[j, i] = normalize_adjacency[j, i]
                            elif self.hop_dis[j, self.center] > self.hop_dis[i, self.center]:
                                a_close[j, i] = normalize_adjacency[j, i]
                            else:
                                a_further[j, i] = normalize_adjacency[j, i]
                if hop == 0:
                    A.append(a_root)
                else:
                    A.append(a_root + a_close)
                    A.append(a_further)
            A = np.stack(A)
            return A
    

    @staticmethod
    def get_hop_distance(num_node, edge, max_hop=1):
        A = np.zeros((num_node, num_node))
        for i, j in edge:
            A[j, i] = 1
            A[i, j] = 1

        hop_dis = np.zeros((num_node, num_node)) + np.inf
        transfer_mat = [np.linalg.matrix_power(A, d) for d in range(max_hop + 1)]
        arrive_mat = (np.stack(transfer_mat) > 0)
        for d in range(max_hop, -1, -1):
            hop_dis[arrive_mat[d]] = d
        return hop_dis


    @staticmethod
    def normalize_digraph(A):
        Dl = np.sum(A, 0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i]**(-1)
        AD = np.dot(A, Dn)
        return AD


    @staticmethod
    def normalize_undigraph(A):
        Dl = np.sum(A, 0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i]**(-0.5)
        DAD = np.dot(np.dot(Dn, A), Dn)
        return DAD

class Graph_J(Graph):
    def __init__(self, layout='cmu', strategy='uniform', max_hop=1, dilation=1):
        super().__init__(layout=layout,max_hop=max_hop,dilation=dilation)
        self.A_j = self.get_adjacency(strategy)

    def __str__(self):
        return self.A_j
    
    def get_edge(self, layout):
        if layout == 'cmu':
            self.num_node = 26
            self_link = [(i, i) for i in range(self.num_node)]
            
            neighbor_link_ = [(1,2),(2,3),(3,4),(5,6),(6,7),(7,8),(1,9),(5,9),
                              (9,10),(10,11),(11,12),(12,13),(13,14),
                              (11,15),(15,16),(16,17),(17,18),(18,19),(17,20),
                              (12,21),(21,22),(22,23),(23,24),(24,25),(23,26)]

            neighbor_link = [(i-1,j-1) for (i,j) in neighbor_link_]
            self.edge = self_link + neighbor_link
            self.center = 10-1
        elif layout == 'h36m':
            self.num_node = 20
            self_link = [(i, i) for i in range(self.num_node)]

            neighbor_link_ = [(1,2),(2,3),(3,4),(5,6),(6,7),(7,8), (1,9),(5,9),
                              (9,10),(10,11),(11,12),(10,13),(13,14), (14,15),
                              (15,16),(10,17),(17,18),(18,19),(19,20)]

            neighbor_link = [(i-1,j-1) for (i,j) in neighbor_link_]
            self.edge = self_link + neighbor_link
            self.center = 10-1
        elif layout == 'amass':
            self.num_node = 24
            self_link = [(i, i) for i in range(self.num_node)]

            neighbor_link_ = [(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11),
                              (0,3),(3,6),(6,9),(9,12),(12,15),
                              (9,13),(13,16),(16,18),(18,20),(20,22),
                              (9,14),(14,17),(17,19),(19,21),(21,23)]
            
            neighbor_link = neighbor_link_
            self.edge = self_link + neighbor_link
            self.center = 0
        elif layout == 'cs_coro':
            self.num_node = 24
            self_link = [(i, i) for i in range(self.num_node)]

            neighbor_link_ = [(0,1),(1,4),(4,7),(7,10),(0,2),(2,5),(5,8),(8,11),
                              (0,3),(3,6),(6,9),(9,12),(12,15),
                              (9,13),(13,16),(16,18),(18,20),(20,22),
                              (9,14),(14,17),(17,19),(19,21),(21,23)]
            
            neighbor_link = neighbor_link_
            self.edge = self_link + neighbor_link
            self.center = 0
    
class Graph_P(Graph):
    def __init__(self, layout='cmu', strategy='uniform', max_hop=1, dilation=1):
        super().__init__(layout=layout,max_hop=max_hop,dilation=dilation)
        self.A_p = self.get_adjacency(strategy)

    def __str__(self):
        return self.A_p
    
    def get_edge(self, layout):
        if layout in ['cmu','h36m','amass','cs_coro']:
            self.num_node = 10
            self_link = [(i, i) for i in range(self.num_node)]
            neighbor_link_ = [(1,2),(3,4),(1,5),(3,5),(5,6),(5,7),(7,8),(5,9),(9,10)]
            neighbor_link = [(i-1,j-1) for (i,j) in neighbor_link_]
            self.edge = self_link + neighbor_link
            self.center = 5-1
    
class Graph_B(Graph):
    def __init__(self, layout='cmu', strategy='uniform', max_hop=1, dilation=1):
        super().__init__(layout=layout,max_hop=max_hop,dilation=dilation)
        self.A_b = self.get_adjacency(strategy)

    def __str__(self):
        return self.A_b
    
    def get_edge(self, layout):
        if layout in ['cmu','h36m','amass','cs_coro']:
            self.num_node = 5
            self_link = [(i, i) for i in range(self.num_node)]
            neighbor_link_ = [(1,3),(2,3),(3,4),(3,5)]
            neighbor_link = [(i-1,j-1) for (i,j) in neighbor_link_]
            self.edge = self_link + neighbor_link
            self.center = 3-1