from vllm.v1.core.kv_cache_manager import KVCacheManager

# TODO:
#   OOP controller
#   build out scorer, budgetor
#   attn scores/rollouts are too heavy for on-line inference; we use them fo find on-line proxies?
#   caching

class BlockEvictor:
    def __init__(self, scorer, agg_func, budget):
        self.scorer = scorer        # scores each token
        self.agg_func = agg_func    # aggregation function for token scores -> block score
        self.budget = budget        # picks what to keep

    def evict(self, kv_cache_manager: KVCacheManager, req_id: str):
        blocks = kv_cache_manager.coordinator.get_blocks(req_id)[0] # <= assumes 1 single-type manager, LLaMA-style
        block_scores = []
        for block in blocks:
            tok_scores = []
            for tok in tok_scores:
                tok_score = self.scorer.score(tok)
                tok_scores.append(tok_score)
            block_score = self.agg_func(tok_scores)
            block_scores.append(block_score)
        evict_ids = self.budget.pick(self)
        # evict -> need to add pruning helpers in hierarchy down to block_pool
        