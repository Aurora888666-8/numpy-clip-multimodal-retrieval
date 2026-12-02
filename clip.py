import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08：计算每张图像与每条文本之间的相似度。"""

        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        # 文本特征：[M, 512] → [512, M]。
        transposed = texts.T

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
        # [N, 512] @ [512, M] → [N, M]。
        # 图像和文本特征已归一化，因此点积就是余弦相似度。
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09：计算图搜文、文搜图两个方向的平均对比损失。"""

        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
        # 输入是 B 对匹配的图片和文字，相似度矩阵为 [B, B]。
        # 第 i 张图片对应第 i 条文字，正确配对位于对角线上。
        similarities = self.similarity(images, texts)

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
        # 使用权重中已有的参数，得到分数缩放系数。
        scale = np.exp(self.weights['logit_scale'])

        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
        # 缩放相似度，得到用于计算概率的分数。
        logits = similarities * scale

        # Step 4: Process both retrieval directions (loop scaffold provided).
        # 原矩阵：每张图片匹配所有文字。
        # 转置矩阵：每条文字匹配所有图片。
        losses = []
        for direction in (logits, logits.T):

            # Step 5: Subtract each row's maximum for numerical stability. (provided)
            # 防止指数运算溢出；这个操作不改变 softmax 概率。
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
            # 计算每行 softmax 的分母。
            exp_scores = np.exp(shifted)
            row_sums = exp_scores.sum(axis=1)

            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
            # 损失 = log(该行指数总和) - 正确配对的平移后分数。
            # 正确配对位于第 i 行、第 i 列。
            row_losses = []
            for i in range(direction.shape[0]):
                loss = math.log(float(row_sums[i])) - float(
                    shifted[i, i]
                )
                row_losses.append(loss)

            # Step 8: Average row losses for this retrieval direction. [TODO-09]
            # 将这个检索方向中所有样本的损失取平均。
            direction_loss = sum(row_losses) / len(row_losses)
            losses.append(direction_loss)

        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
        # 对图搜文和文搜图的损失取平均，返回 Python 浮点数。
        return float(sum(losses) / len(losses))

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        order.sort(key=lambda index: -float(scores[index]))

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')
