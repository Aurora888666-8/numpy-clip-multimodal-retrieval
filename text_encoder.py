import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # [49408,512]
        self.position = weights['positional_embedding']    # [77,512]
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']       # [512,512]

    def embed(self, tokens):
        """Provided: Look up word vectors and add the learned positions."""
        # Step 1: Gather one 512-feature vector per token; [B,77,512].
        words = self.embedding[tokens]

        # Step 2: Add positions by broadcasting over the batch axis.
        return words + self.position

    def __call__(self, tokens):
        """TODO-07：将文本转换为单位长度的 512 维特征。"""

        # Step 1: Look up word vectors and add positions; [B,77,512]. (provided)
        # 将 token 编号转换成特征，并加入位置信息。
        # 输出形状为 [B, 77, 512]。
        x = self.embed(tokens)

        # Step 2: Run all 12 Transformer layers, hiding future tokens. [TODO-07]
        # 文本每个位置只能查看自身及之前的位置。
        for block in self.blocks:
            x = block(x, causal=True)

        # Step 3: Apply feature normalization to all output tokens; [B,77,512]. (provided)
        # 对所有位置的输出特征进行归一化。
        x = self.post_norm(x)

        # Step 4: Locate the first EOT=49407 token for each sample; [B]. [TODO-07]
        # EOT 是文本结束标记，编号为 49407。
        # 逐条文本查找第一个 EOT 的位置。
        eot_positions = []
        for row in tokens:
            for position in range(len(row)):
                if row[position] == 49407:
                    eot_positions.append(position)
                    break

        # Step 5: Slice one EOT vector per sample, then stack; [B,512]. [TODO-07]
        # 使用结束标记处的特征表示整段文本。
        pooled = []
        for sample in range(tokens.shape[0]):
            position = eot_positions[sample]
            pooled.append(x[sample, position, :])
        pooled = np.stack(pooled, axis=0)

        # Step 6: Project pooled vectors into the shared space; [B,512]. [TODO-07]
        # 投影到与图像相同的特征空间，得到 [B, 512]。
        # projection 已经是 [输入维度, 输出维度]，不需要转置。
        output = pooled @ self.projection

        # Step 7: Sum squared features, then take sqrt for row lengths; [B,1]. (provided)
        # 计算每条文本特征的向量长度。
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 8: Clamp lengths below 1e-12 with boolean indexing. (provided)
        # 防止除以 0 或极小的数。
        lengths[lengths < 1e-12] = 1e-12

        # Step 9: Divide each vector by its length using broadcasting; [B,512]. (provided)
        # 输出单位长度的文本特征。
        return output / lengths