import math
import numpy as np


class LayerNorm:
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def __call__(self, x):
        """Provided: Normalize each token's features; input/output [B,L,D]."""
        # Step 1: Average the last axis and retain it for broadcasting; [B,L,1].
        mean = x.mean(axis=-1, keepdims=True)

        # Step 2: Subtract the mean from each feature; [B,L,D].
        centered = x - mean

        # Step 3: Average squared deviations to obtain the variance; [B,L,1].
        variance = (centered * centered).mean(axis=-1, keepdims=True)

        # Step 4: Divide by sqrt(variance + 1e-5) to avoid division by zero.
        normalized = centered / np.sqrt(variance + 1e-5)

        # Step 5: Apply the learned scale and bias by broadcasting; [B,L,D].
        return normalized * self.weight + self.bias


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight'] # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads                  # 64

    def split_heads(self, x):
        """TODO-02：把每个位置的特征拆成多个注意力头。"""

        # Step 1: Separate head and feature axes; [B,L,D] -> [B,L,H,64]. [TODO-02]
        # B：一次处理的样本数量；L：每个样本包含的位置数量。
        # self.heads：分成多少个头；self.head_dim：每个头包含多少个数字。
        # 将最后一维 D 拆成“头数 × 每个头的维度”。
        x = x.reshape(
            x.shape[0],
            x.shape[1],
            self.heads,
            self.head_dim
        )

        # Step 2: Move the head axis before tokens; [B,L,H,64] -> [B,H,L,64]. [TODO-02]
        # 原来的维度编号是 0、1、2、3。
        # 交换第 1、2 号维度，让“头数”排在“位置数量”前面。
        return x.transpose(0, 2, 1, 3)
    
    def __call__(self, x, causal=False):
        """TODO-03：计算多头注意力，输入和输出均为 [B, L, D]。"""

        # Step 1: Apply the combined linear projection; [B,L,D] -> [B,L,3D]. [TODO-03]
        # @ 表示矩阵乘法；权重保存为 [输出维度, 输入维度]，需要转置。
        # 一次计算出 Q、K、V，形状为 [B, L, 3D]。
        qkv = x @ self.qkv_weight.T + self.qkv_bias

        # Step 2: Slice the last axis into three D-feature arrays Q, K and V. [TODO-03]
        # Q 用于发出查询，K 用于计算匹配程度，V 提供待汇总的信息。
        q = qkv[:, :, :self.width]
        k = qkv[:, :, self.width:2 * self.width]
        v = qkv[:, :, 2 * self.width:]

        # Step 3: Split each array into H heads; [B,L,D] -> [B,H,L,64]. (provided)
        # 将 Q、K、V 分别拆成多个头：[B, H, L, 64]。
        q = self.split_heads(q)
        k = self.split_heads(k)
        v = self.split_heads(v)

        # Step 4: Transpose K's last two axes; [B,H,L,64] -> [B,H,64,L]. [TODO-03]
        # 把 K 变为 [B, H, 64, L]，为矩阵乘法做准备。
        k_transposed = k.transpose(0, 1, 3, 2)

        # Step 5: Multiply Q by K-transposed and divide by sqrt(64); [B,H,L,L]. [TODO-03]
        # 每个位置的 Q 与各位置的 K 比较，得到 [B, H, L, L]。
        # 除以每个头维度的平方根，控制分数大小。
        scores = (q @ k_transposed) / math.sqrt(self.head_dim)

        # Step 6: This OpenCLIP checkpoint has no text padding-key mask. (provided)
        # 保留原模型设置，不额外添加填充位置掩码。

        # Step 7: For causal text attention, hide keys after each query position. (provided)
        # 文本编码时，每个位置只能查看自身及之前的位置。
        # 将未来位置设为很小的数，后续得到的注意力概率接近 0。
        if causal:
            for query in range(x.shape[1]):
                scores[:, :, query, query + 1:] = -1e9

        # Step 8: Subtract each row's maximum before exponentiating; [B,H,L,1]. [TODO-03]
        # 计算 softmax 前先减去每行最大值，防止指数运算溢出。
        row_max = scores.max(axis=-1, keepdims=True)
        shifted = scores - row_max

        # Step 9: Exponentiate the shifted scores; [B,H,L,L]. [TODO-03]
        # 对平移后的分数取指数。
        exp_scores = np.exp(shifted)

        # Step 10: Divide by each row's sum to obtain attention probabilities. [TODO-03]
        # 每个数除以所在行的总和，使每行概率之和为 1。
        probabilities = exp_scores / exp_scores.sum(
            axis=-1, keepdims=True
        )

        # Step 11: Weight the values by these probabilities; [B,H,L,64]. [TODO-03]
        # 按注意力概率汇总 V，得到 [B, H, L, 64]。
        output = probabilities @ v

        # Step 12: Move tokens before heads; [B,H,L,64] -> [B,L,H,64]. [TODO-03]
        # [B, H, L, 64] → [B, L, H, 64]。
        output = output.transpose(0, 2, 1, 3)

        # Step 13: Join H heads back into D features; [B,L,H,64] -> [B,L,D]. [TODO-03]
        # 把多个头合并，恢复成 [B, L, D]。
        output = output.reshape(
            x.shape[0], x.shape[1], self.width
        )

        # Step 14: Apply the output linear projection; [B,L,D]. [TODO-03]
        # 对合并后的特征进行线性变换，输出仍为 [B, L, D]。
        return output @ self.out_weight.T + self.out_bias

class GELU:
    def __call__(self, x):
        """Provided: Exact OpenCLIP GELU using basic loops and standard-library erf."""
        # Step 1: Flatten the array to visit scalar values with a plain Python loop.
        values = x.reshape(-1)
        activated = []

        # Step 2: Evaluate erf(x/sqrt(2)); math.erf is a Python standard-library function.
        divisor = math.sqrt(2.0)
        for value in values:
            activated.append(math.erf(float(value) / divisor))

        # Step 3: Restore the original shape and float32 dtype.
        erf_values = np.array(activated, dtype='float32').reshape(x.shape)

        # Step 4: Apply GELU(x)=0.5*x*(1+erf(x/sqrt(2))), matching the actual weights.
        return 0.5 * x * (1.0 + erf_values)


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'],weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'],weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights,prefix+'.attn',heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        """TODO-04：连接注意力、MLP 和两次残差连接。"""

        # Step 1: Normalize features before attention; [B,L,D]. [TODO-04]
        # 先对输入特征进行归一化。
        normalized = self.norm1(x)

        # Step 2: Run attention with the supplied causal settings. [TODO-04]
        # 文本使用因果注意力，图像不需要；设置由调用者传入。
        attention_output = self.attention(
            normalized, causal=causal
        )

        # Step 3: Add the attention output to the original input (first residual). [TODO-04]
        # 第一次残差连接：把注意力结果加回原输入。
        x = x + attention_output

        # Step 4: Normalize again before the MLP; [B,L,D]. [TODO-04]
        # 在进入多层感知机 MLP 前，再次归一化。
        hidden = self.norm2(x)

        # Step 5: Apply the first linear layer; [B,L,D] -> [B,L,4D]. [TODO-04]
        # 将特征维度从 D 扩大到 4D。
        hidden = hidden @ self.fc1_weight.T + self.fc1_bias

        # Step 6: Apply GELU to the 4D hidden features. [TODO-04]
        # 加入非线性变换，使用老师已经提供的 GELU。
        hidden = self.gelu(hidden)

        # Step 7: Apply the second linear layer; [B,L,4D] -> [B,L,D]. [TODO-04]
        # 将特征维度从 4D 变回 D。
        hidden = hidden @ self.fc2_weight.T + self.fc2_bias

        # Step 8: Add the MLP output to x (second residual); [B,L,D]. [TODO-04]
        # 第二次残差连接：把 MLP 结果加回它的输入。
        return x + hidden

class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072) # [768,3072]
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']             # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = []
        for layer in range(12):
            prefix = 'visual.transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 12))
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']                           # [768,512]

    def patchify(self, images):
        """TODO-01：将图片拆成 49 个小块，每块包含 3072 个数字。"""

        # Step 1: Separate patch-grid axes from pixels; [B,3,7,32,7,32]. [TODO-01]
        # 输入形状：[B, 3, 224, 224]。
        # 将高度、宽度分别拆成 7 × 32。
        x = images.reshape(images.shape[0], 3, 7, 32, 7, 32)

        # Step 2: Put patch rows/columns before patch pixels; [B,7,7,3,32,32]. [TODO-01]
        # 调整为：[B, 块行, 块列, 颜色, 块内行, 块内列]。
        x = x.transpose(0, 2, 4, 1, 3, 5)

        # Step 3: Flatten in row-major patch order; 49 patches, 3*32*32=3072 pixels. [TODO-01]
        # 7 × 7 = 49 块；每块有 3 × 32 × 32 = 3072 个数字。
        return x.reshape(images.shape[0], 49, 3072)

    def embed(self, images):
        """TODO-05：构造图像序列，输出形状为 [B, 50, 768]。"""

        # Step 1: Turn the pixels into forty-nine patch vectors; [B,49,3072]. (provided)
        # 将图片拆成 49 个小块，得到 [B, 49, 3072]。
        patches = self.patchify(images)

        # Step 2: Project each patch to 768 features; [B,49,768]. [TODO-05]
        # 将每块的 3072 个数字转换成 768 维特征。
        # patch_weight 为 [768, 3072]，所以需要转置。
        patches = patches @ self.patch_weight.T

        # Step 3: Repeat the CLS token for every image; [1,1,768] -> [B,1,768]. (provided)
        # 每张图片都分配一个 CLS 标记，用于最终汇总整张图片的信息。
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # Step 4: Prepend CLS to the patch sequence; [B,50,768]. [TODO-05]
        # 沿着序列维度拼接：1 个 CLS + 49 个小块 = 50 个位置。
        x = np.concatenate([cls, patches], axis=1)

        # Step 5: Add the learned position vectors by broadcasting; [B,50,768]. [TODO-05]
        # 加入位置信息，让模型区分每个小块所在的位置。
        return x + self.position

    def __call__(self, images):
        """TODO-06：将图像转换为单位长度的 512 维特征。"""

        # Step 1: Build patch/CLS embeddings; [B,50,768]. (provided)
        # 得到包含 CLS 和图片小块的序列：[B, 50, 768]。
        x = self.embed(images)

        # Step 2: Normalize the visual tokens before the Transformer. [TODO-06]
        # 进入 Transformer 前先归一化。
        x = self.pre_norm(x)

        # Step 3: Run all 12 Transformer layers with all image tokens visible. [TODO-06]
        # 图像的小块之间可以互相查看，因此 causal=False。
        for block in self.blocks:
            x = block(x, causal=False)

        # Step 4: Select CLS at token zero; [B,50,768] -> [B,768]. [TODO-06]
        # 取第 0 个位置的 CLS 特征，得到 [B, 768]。
        cls = x[:, 0, :]

        # Step 5: Normalize CLS, then project into the shared space; [B,512]. [TODO-06]
        # 先归一化，再将 768 维转换成图文共享的 512 维。
        # projection 已经是 [输入维度, 输出维度]，不需要转置。
        output = self.post_norm(cls) @ self.projection

        # Step 6: Sum squared features, then take sqrt for row lengths; [B,1]. [TODO-06]
        # 向量长度 = 各元素平方之和再开平方。
        # 保留最后一维，长度数组形状为 [B, 1]。
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 7: Clamp lengths below 1e-12 with boolean indexing. [TODO-06]
        # 防止后面除以 0 或极小的数。
        lengths[lengths < 1e-12] = 1e-12

        # Step 8: Divide each vector by its length using broadcasting; [B,512]. [TODO-06]
        # 得到长度为 1 的图像特征，形状为 [B, 512]。
        return output / lengths

