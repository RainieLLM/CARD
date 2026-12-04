#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
compute_embeddings.py (CARD-ready version)

Supports:
  - Topic Writing
  - Abstract Generation
  - LaMP-4 Headline Generation (residual style vector)
  - LaMP-7 Paraphrase (tweet-level mean pooling)

For LaMP-7:
    user_vec = mean( encode(tweet_i) )
Using embedding model:
    BAAI/bge-m3 (1024-dimensional)

This embedding design is optimized for CARD:
    cluster-level LoRA + user preference vector
"""

import json
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm
import os
from typing import List, Dict, Any, Tuple
import argparse
from collections import defaultdict


# ================================================================
# EmbeddingComputer
# ================================================================

class EmbeddingComputer:

    def __init__(self, embedding_model: str = "BAAI/bge-m3", device: str = "cuda"):
        self.embedding_model_name = embedding_model
        self.device = device

        # Enable TF32 for speed on Ampere/Hopper
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        print(f"Loading embedding model: {embedding_model}")

        # BGE-m3 dimension = 1024
        self.embedding_dim = 1024

        if embedding_model.startswith("bert"):
            # Use raw transformer for BERT models
            self.embedding_model = self._load_bert_model(embedding_model)
        else:
            # SentenceTransformer for BGE-m3 / BGE-large / MPNet etc.
            self.embedding_model = SentenceTransformer(embedding_model, device=self.device)

        print("Embedding model loaded.\n")

    # ------------------------------------------------------------
    # Loading BERT model
    # ------------------------------------------------------------
    def _load_bert_model(self, model_name: str):
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model = model.to(self.device)
        model.eval()
        return {"model": model, "tokenizer": tokenizer}

    # ------------------------------------------------------------
    # Task type detector
    # ------------------------------------------------------------
    def detect_task_type(self, data: List[Dict[str, Any]]) -> str:
        if len(data) == 0:
            return "unknown"

        first = data[0]

        # Topic Writing
        if "author" in first:
            return "topic_writing"

        # Abstract Generation
        if "name" in first:
            return "abstract_generation"

        # LaMP-4 Headline (title-text pairs)
        if "id" in first and "input" in first and "profile" in first:
            prof = first.get("profile", [])
            if len(prof) > 0 and ("text" in prof[0] and "title" in prof[0]):
                return "lamp4_headline"

        # LaMP-7 Paraphrase (profile with text only)
        if "id" in first and "input" in first and "profile" in first:
            prof = first.get("profile", [])
            if len(prof) > 0 and ("text" in prof[0] and "title" not in prof[0]):
                return "lamp7_paraphrase"

        return "unknown"

    # ============================================================
    # Topic Writing Extractor
    # ============================================================
    def extract_user_texts_topic_writing(self, data):
        MAX_POSTS = 50
        user_texts = []
        user_ids = []

        for item in tqdm(data, desc="Extract Topic-Writing texts"):
            uid = item.get("author", "unknown")
            user_ids.append(uid)

            profile = item.get("profile", [])[:MAX_POSTS]
            texts = []

            for p in profile:
                inp = p.get("input", "")
                out = p.get("output", "")
                if inp and out:
                    texts.append(f"{inp} {out}")

            user_texts.append(" ".join(texts))

        return user_texts, user_ids

    # ============================================================
    # Abstract Generation Extractor
    # ============================================================
    def extract_user_texts_abstract(self, data):
        MAX_PAPERS = 50
        user_texts = []
        user_ids = []

        for item in tqdm(data, desc="Extract Abstract texts"):
            uid = item.get("name", "unknown")
            user_ids.append(uid)

            profile = item.get("profile", [])[:MAX_PAPERS]
            texts = []

            for p in profile:
                title = p.get("title", "")
                abstract = p.get("abstract", "")
                if title and abstract:
                    texts.append(f"{title} {abstract}")

            user_texts.append(" ".join(texts))

        return user_texts, user_ids

    # ============================================================
    # *** LaMP-7 Paraphrase Extractor (tweet-level mean pooling) ***
    # ============================================================
    def extract_user_texts_lamp7(self, data):
        """
        LaMP-7:
            user_vec = mean( encode(tweet_i) )
        This captures personal writing style more accurately than
        encoding concatenated text.
        """
        MAX_POSTS = 50
        user_embeddings = []
        user_ids = []

        for item in tqdm(data, desc="Extract LaMP-7 tweets (mean pooling)"):
            uid = str(item.get("id", "unknown"))
            user_ids.append(uid)

            profile = item.get("profile", [])[:MAX_POSTS]
            tweets = [p.get("text", "").strip() for p in profile if p.get("text")]

            if len(tweets) == 0:
                user_embeddings.append(np.zeros(self.embedding_dim))
                continue

            # encode each tweet independently
            tweet_embs = self.embedding_model.encode(
                tweets,
                convert_to_numpy=True,
                show_progress_bar=False
            )

            # mean pooling
            mean_vec = np.mean(tweet_embs, axis=0)
            user_embeddings.append(mean_vec)

        return np.vstack(user_embeddings), user_ids

    # ============================================================
    # LaMP-4 residual style embedding
    # ============================================================
    def compute_lamp4_style_embeddings_from_profile(
        self, data, max_articles_per_user=50, batch_size=128
    ):
        if isinstance(self.embedding_model, dict):
            raise ValueError("LaMP-4 requires SentenceTransformer models.")

        all_articles = []
        all_headlines = []
        user_ids_flat = []

        for item in tqdm(data, desc="Collect (text,title) pairs"):
            uid = str(item.get("id", "unknown"))
            profile = item.get("profile", [])[:max_articles_per_user]

            for p in profile:
                text = p.get("text", "").strip()
                title = p.get("title", "").strip()
                if text and title:
                    all_articles.append(text)
                    all_headlines.append(title)
                    user_ids_flat.append(uid)

        print("Encoding articles...")
        art_embs = self.embedding_model.encode(all_articles, convert_to_numpy=True)
        print("Encoding headlines...")
        head_embs = self.embedding_model.encode(all_headlines, convert_to_numpy=True)

        style = head_embs - art_embs

        # group by user
        user_map = defaultdict(list)
        for vec, uid in zip(style, user_ids_flat):
            user_map[uid].append(vec)

        user_ids = []
        user_embs = []
        for uid, vecs in user_map.items():
            user_ids.append(uid)
            user_embs.append(np.mean(vecs, axis=0))

        return np.vstack(user_embs), user_ids

    # ============================================================
    # Compute embeddings for non-LaMP7 tasks
    # ============================================================
    def compute_embeddings_optimized(self, texts: List[str]):
        """
        For Topic-Writing / Abstract tasks where we encode full text at once.
        """
        all_embs = self.embedding_model.encode(
            texts, convert_to_numpy=True, show_progress_bar=True
        )
        return all_embs

    # ============================================================
    # Save final embeddings
    # ============================================================
    def save_embeddings(self, embeddings, user_ids, output_dir, extra_meta=None):
        os.makedirs(output_dir, exist_ok=True)

        np.save(os.path.join(output_dir, "embeddings.npy"), embeddings)
        with open(os.path.join(output_dir, "user_ids.json"), "w") as f:
            json.dump(user_ids, f, indent=2)

        meta = {
            "embedding_model": self.embedding_model_name,
            "num_users": len(user_ids),
            "embedding_dim": embeddings.shape[1],
        }
        if extra_meta:
            meta.update(extra_meta)

        with open(os.path.join(output_dir, "embedding_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    # ============================================================
    # Main dispatcher
    # ============================================================
    def run(self, data_path: str, output_dir: str):
        print("Running embedding extraction...\n")

        with open(data_path, "r") as f:
            data = json.load(f)

        print(f"Loaded {len(data)} records.")
        task_type = self.detect_task_type(data)
        print(f"Detected task type: {task_type}\n")

        # LaMP-4
        if task_type == "lamp4_headline":
            embeddings, user_ids = self.compute_lamp4_style_embeddings_from_profile(data)
            extra = {"task_type": task_type}

        # LaMP-7 (tweet-level mean pooling)
        elif task_type == "lamp7_paraphrase":
            embeddings, user_ids = self.extract_user_texts_lamp7(data)
            extra = {"task_type": task_type}

        # Topic Writing
        elif task_type == "topic_writing":
            texts, user_ids = self.extract_user_texts_topic_writing(data)
            embeddings = self.compute_embeddings_optimized(texts)
            extra = {"task_type": task_type}

        # Abstract Generation
        elif task_type == "abstract_generation":
            texts, user_ids = self.extract_user_texts_abstract(data)
            embeddings = self.compute_embeddings_optimized(texts)
            extra = {"task_type": task_type}

        else:
            raise ValueError(f"Unknown task type: {task_type}")

        self.save_embeddings(embeddings, user_ids, output_dir, extra_meta=extra)
        print("\n=== Done ===\n")


# ================================================================
# CLI
# ================================================================

def main():
    parser = argparse.ArgumentParser(description="Compute user embeddings (CARD-ready)")
    
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to LaMP / LongLaMP dataset JSON"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save embeddings"
    )

    parser.add_argument(
        "--embedding_model",
        type=str,
        default="BAAI/bge-m3",
        help="Embedding model name"
    )

    args = parser.parse_args()

    comp = EmbeddingComputer(embedding_model=args.embedding_model)
    comp.run(args.data_path, args.output_dir)


if __name__ == "__main__":
    main()
