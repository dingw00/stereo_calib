# 极线残差优化双目外参 $(R, \mathbf{t})$ 原理详解（新手友好版）

本文是[双目动态重标定方案](./双目动态重标定方案.md)的配套原理读物，专门解释**如何利用自然场景中的特征匹配点，通过“极线残差”来优化双目相机的相对旋转 $R$ 和平移 $\mathbf{t}$**，以及为什么还需要结合标定板来恢复真实尺度。

为了方便阅读，文中为每个关键数学概念都配了 **“新手知识小卡片”**。遇到陌生符号时，可以先看小卡片或文末的**符号速查表**。

---

## 0. 先建立直觉：极线优化到底在做什么？

想象你用**左眼**和**右眼**同时看房间里的一个杯子把手：

1. 如果你只知道左眼看到这个把手在画面里的位置，你其实不知道它离你有多远——它可能在 1 米处，也可能在 2 米处，但一定在左眼发出的一条**视线（射线）**上。
2. 当你把这条左眼视线投影到**右眼画面**中时，它就变成了一条直线。这条直线叫做**极线（Epipolar Line）**。
3. **关键几何规律**：只要左右眼的相对位置和朝向 $(R, \mathbf{t})$ 是准的，右眼看到的同一个杯子把手，**必然严丝合缝地落在这条极线上**。
4. **如果相机磕碰/温漂了**：我们脑子里记着的旧 $(R, \mathbf{t})$ 不准了，按旧参数画出来的极线就会“偏掉”，右图里实际匹配到的点就会掉在极线外面——这个偏离的距离，就是**极线残差**。
5. **优化的本质**：不断微调候选的 $(R, \mathbf{t})$，让画面里成百上千对匹配点，**全都尽可能贴紧各自对应的极线**。

```text
  旧的 (R, t) 不准                   优化后的 (R, t) 变准
  右图极线:  ───────────────          右图极线:  ────●──────────
                 ▲                               (点落在线上，
                 │ 极线残差大                     极线残差接近 0)
                 ● 右图实际匹配点
```

下面我们一步步把这套直觉翻译成数学公式。

---

## 1. 第一步：把像素坐标变成“纯粹的视线方向”

左右相机的原始输出是像素坐标 $(u, v)$（单位：像素），但不同镜头有不同焦距、主点和畸变。为了直接研究两个相机之间的纯粹三维几何关系，我们要先把匹配点**去畸变**并**归一化**。

对第 $i$ 对匹配点，预处理后得到归一化相机坐标（写成 3 维齐次列向量）：

$$
\mathbf{x}_{L,i} = \begin{bmatrix} x_{L,i} \\ y_{L,i} \\ 1 \end{bmatrix}, \qquad
\mathbf{x}_{R,i} = \begin{bmatrix} x_{R,i} \\ y_{R,i} \\ 1 \end{bmatrix}
$$

> ### 🃏 知识小卡片 1：什么是“归一化相机坐标”和“齐次坐标”？
>
> - **去畸变**：镜头（尤其是广角镜头）会把直线拍弯。用已知的畸变参数 $D$ 把弯的点“掰直”，还原成理想针孔相机拍出来的像素 $(u', v')$。
> - **归一化**：用相机内参 $K$ 把像素坐标换算成“前方 $Z = 1$ 米的虚拟成像平面上的坐标”：
>   $$
>   x = \frac{u' - c_x}{f_x}, \qquad y = \frac{v' - c_y}{f_y}
>   $$
>   这样做的好处是**去掉了焦距和分辨率的干扰**，$[x, y, 1]^\top$ 直接就代表了相机光心指向该物体的一条**三维方向向量**！
> - **齐次坐标**：在二维坐标 $(x, y)$ 末尾补一个 `1` 变成三维向量 $[x, y, 1]^\top$，这样就能直接和 $3 \times 3$ 矩阵相乘，写公式特别方便。

---

## 2. 第二步：用 $(R, \mathbf{t})$ 构造本质矩阵 $E$

我们约定双目外参 $(R, \mathbf{t})$ 表示**从左相机坐标系到右相机坐标系的刚体变换**：

$$
\mathbf{p}_R = R\,\mathbf{p}_L + \mathbf{t}
$$

- $\mathbf{p}_L, \mathbf{p}_R \in \mathbb{R}^3$：同一个三维空间点在左、右相机坐标系下的坐标（单位：米）。
- $R \in SO(3)$：$3 \times 3$ 旋转矩阵，描述右相机相对左相机的朝向。
- $\mathbf{t} = [t_x, t_y, t_z]^\top \in \mathbb{R}^3$：平移向量。

给定当前候选的 $(R, \mathbf{t})$，构造 $3 \times 3$ 的**本质矩阵（Essential Matrix）** $E$：

$$
E(R, \mathbf{t}) = [\mathbf{t}]_\times R
$$

其中 $[\mathbf{t}]_\times$ 是由向量 $\mathbf{t}$ 构造的反对称矩阵：

$$
[\mathbf{t}]_\times =
\begin{bmatrix}
0 & -t_z & t_y \\
t_z & 0 & -t_x \\
-t_y & t_x & 0
\end{bmatrix}
$$

理想情况下，每一对真实匹配点都满足著名的**对极约束**：

$$
\mathbf{x}_{R,i}^\top E\,\mathbf{x}_{L,i} = 0
$$

> ### 🃏 知识小卡片 2：反对称矩阵 $[\mathbf{t}]_\times$ 是什么？别被吓到！
>
> 高中/大学线代学过两个三维向量的**叉乘** $\mathbf{t} \times \mathbf{a}$，结果是一个同时垂直于 $\mathbf{t}$ 和 $\mathbf{a}$ 的新向量。
>
> 如果你把叉乘公式展开：
> $$
> \mathbf{t} \times \mathbf{a} =
> \begin{bmatrix}
> t_y a_z - t_z a_y \\
> t_z a_x - t_x a_z \\
> t_x a_y - t_y a_x
> \end{bmatrix}
> =
> \underbrace{
> \begin{bmatrix}
> 0 & -t_z & t_y \\
> t_z & 0 & -t_x \\
> -t_y & t_x & 0
> \end{bmatrix}
> }_{[\mathbf{t}]_\times}
> \begin{bmatrix} a_x \\ a_y \\ a_z \end{bmatrix}
> $$
> 所以 **$[\mathbf{t}]_\times$ 没有任何神秘之处，它只是把“左乘向量 $\mathbf{t}$ 做叉乘”改写成矩阵乘法**，方便把 $\mathbf{t}$ 和 $R$ 合并成一个矩阵 $E = [\mathbf{t}]_\times R$。

> ### 🃏 知识小卡片 3：对极约束 $\mathbf{x}_R^\top E \mathbf{x}_L = 0$ 是怎么推导出来的？（3 步看懂）
>
> 设三维物体点为 $P$，左相机光心 $O_L$、右相机光心 $O_R$。这三个点 $O_L, O_R, P$ 一定共面（构成一个三角形，称为**极平面**）：
>
> 1. 起点是坐标变换公式：$\mathbf{p}_R = R\mathbf{p}_L + \mathbf{t}$。
> 2. 两边同时左叉乘 $\mathbf{t}$（因为 $\mathbf{t} \times \mathbf{t} = \mathbf{0}$，可以把后面的 $+\mathbf{t}$ 消掉）：
>    $$
>    \mathbf{t} \times \mathbf{p}_R = \mathbf{t} \times (R\mathbf{p}_L)
>    $$
> 3. 两边同时点乘 $\mathbf{p}_R$（因为 $\mathbf{t} \times \mathbf{p}_R$ 垂直于 $\mathbf{p}_R$，点乘结果必为 $0$）：
>    $$
>    \mathbf{p}_R^\top (\mathbf{t} \times R\mathbf{p}_L) = 0 \quad \Longrightarrow \quad \mathbf{p}_R^\top [\mathbf{t}]_\times R\,\mathbf{p}_L = 0
>    $$
> 4. 由于归一化坐标 $\mathbf{x}_L = \mathbf{p}_L / Z_L$、$\mathbf{x}_R = \mathbf{p}_R / Z_R$ 只是把 $\mathbf{p}_L, \mathbf{p}_R$ 各自除了一个正数深度 $Z$，等号右边仍是 $0$，于是得到：
>    $$
>    \mathbf{x}_R^\top E\,\mathbf{x}_L = 0
>    $$
> **一句话记住它的几何含义**：左眼视线、右眼视线和两眼连线（基线）必须在同一个平面上，否则两条视线在三维空间里根本相交不到同一个点！

---

## 3. 第三步：把“对极约束”变成可衡量的几何残差（Sampson 残差）

把当前候选的 $(R, \mathbf{t})$ 代入 $\mathbf{x}_{R,i}^\top E\,\mathbf{x}_{L,i}$ 时，由于噪声和参数误差，结果通常不等于 $0$，而是一个非零数 $e_i = \mathbf{x}_{R,i}^\top E\,\mathbf{x}_{L,i}$。

但我们**不能直接拿 $e_i$ 当优化残差**（原因见小卡片 4）。实际中我们先算出左右两条极线向量：

$$
\mathbf{l}_{R,i} = E\,\mathbf{x}_{L,i} = \begin{bmatrix} a_R \\ b_R \\ c_R \end{bmatrix}, \qquad
\mathbf{l}_{L,i} = E^\top \mathbf{x}_{R,i} = \begin{bmatrix} a_L \\ b_L \\ c_L \end{bmatrix}
$$

然后计算**带符号的一阶 Sampson 残差**：

$$
r_i(R, \mathbf{t}) = \frac{\mathbf{x}_{R,i}^\top E\,\mathbf{x}_{L,i}}{\sqrt{a_R^2 + b_R^2 + a_L^2 + b_L^2}}
$$

- $r_i = 0$：匹配点完美落在极线上；
- $|r_i|$ 越大：当前 $(R, \mathbf{t})$ 与该对匹配点越矛盾；
- 若分母接近 $0$（退化点或接近极点），应剔除该点避免除零不稳定。

> ### 🃏 知识小卡片 4：Sampson 残差的分母 $\sqrt{a_R^2 + b_R^2 + a_L^2 + b_L^2}$ 是干嘛的？
>
> 回忆一下初中解析几何的**点到直线距离公式**：
> 平面上直线 $ax + by + c = 0$（可写成 $\mathbf{l}^\top \mathbf{x} = 0$，其中 $\mathbf{l} = [a, b, c]^\top, \mathbf{x} = [x, y, 1]^\top$），点 $(x, y)$ 到这条直线的真实几何距离是：
> $$
> d = \frac{|ax + by + c|}{\sqrt{a^2 + b^2}}
> $$
> 分子 $|ax+by+c|$ 叫**代数误差**。如果把直线方程两边同时乘以 $100$，直线还是同一条直线，但分子扩大了 $100$ 倍！只有除以 $\sqrt{a^2+b^2}$ 之后，它才是真正的几何距离。
>
> 同理，在双目中：
> - 右图点到右极线 $\mathbf{l}_R = [a_R, b_R, c_R]^\top$ 的距离分母是 $\sqrt{a_R^2 + b_R^2}$；
> - 左图点到左极线 $\mathbf{l}_L = [a_L, b_L, c_L]^\top$ 的距离分母是 $\sqrt{a_L^2 + b_L^2}$；
> - **Sampson 残差**把左右两侧的误差合在一起考虑，分母取 $\sqrt{a_R^2 + b_R^2 + a_L^2 + b_L^2}$，它等价于“把左右两个观测点各自微调一点点，使它们严格满足对极约束所需的最小总移动距离”的一阶近似，而且**对左右图完全对称**。

---

## 4. 第四步：把所有匹配点的残差合成总损失

一张图里有几百上千对匹配点，我们把所有点的残差先按观测噪声标准差 $\sigma_i$ 归一化，再通过**鲁棒核函数** $\rho(\cdot)$ 求和，得到自然场景的极线总损失：

$$
L_{\text{epi}}(R, \mathbf{t}) = \sum_{i=1}^{N} \rho\!\left( \left(\frac{r_i(R, \mathbf{t})}{\sigma_i}\right)^2 \right)
$$

> ### 🃏 知识小卡片 5：为什么不直接算平方和 $\sum r_i^2$，非要套一个鲁棒核 $\rho(\cdot)$？
>
> 特征匹配（如 SIFT）难免混进少量**误匹配（外点）**——比如把左图的桌子角匹配到了右图的椅子腿，它的残差可能比正常点大几十倍。
>
> - **普通最小二乘**（直接平方 $s = r^2$）：大残差一平方会变成天文数字，优化器为了迁就这几个错点，会把原本正确的 $(R, \mathbf{t})$ 拉歪。
> - **鲁棒核（如 Huber / Cauchy）**：
>   - 当残差很小时，$\rho(r^2) \approx r^2$，跟普通最小二乘一样精确；
>   - 当残差很大时，$\rho(r^2)$ 增长变得很慢（线性或对数增长），相当于自动给疑似错点**降权**，不让它带偏全局结果。

---

## 5. 第五步：求解器如何一步步迭代更新 $(R, \mathbf{t})$？

目标函数 $L_{\text{epi}}(R, \mathbf{t})$ 写好了，接下来交给非线性优化器（如 Ceres）从旧标定 $(R_0, \mathbf{t}_0)$ 出发，反复迭代把损失压到最低。

### 5.1 如何表示“对 $R$ 和 $\mathbf{t}$ 的微小调整”？

平移 $\mathbf{t}$ 有 3 个自由度，直接加减增量 $\delta\mathbf{t} \in \mathbb{R}^3$ 就行；但旋转矩阵 $R$ 虽然有 9 个数字，实际只有 **3 个自由度**（俯仰、偏航、滚转），必须满足 $R^\top R = I$ 且 $\det(R) = 1$。

所以我们用 6 维微小增量向量 $\boldsymbol{\xi}$ 来更新参数：

$$
\boldsymbol{\xi} = \begin{bmatrix} \delta\boldsymbol{\theta} \\ \delta\mathbf{t} \end{bmatrix} \in \mathbb{R}^6
$$

$$
R_{\text{new}} = \exp([\delta\boldsymbol{\theta}]_\times)\, R_{\text{old}}, \qquad
\mathbf{t}_{\text{new}} = \mathbf{t}_{\text{old}} + \delta\mathbf{t}
$$

> ### 🃏 知识小卡片 6：$SO(3)$ 流形和 $\exp([\delta\boldsymbol{\theta}]_\times)$ 到底是什么意思？
>
> - **$SO(3)$**：就是“所有合法三维旋转矩阵组成的集合”。如果直接拿 $R_{\text{old}}$ 的 9 个元素做加法 $R_{\text{old}} + \Delta R$，加出来的矩阵通常**不再是合法旋转矩阵**（会把物体拉变形甚至镜像翻转）。
> - **$\delta\boldsymbol{\theta} \in \mathbb{R}^3$（旋转向量 / 李代数增量）**：
>   - 它的**方向**表示“准备绕哪根轴转”；
>   - 它的**长度** $\|\delta\boldsymbol{\theta}\|$ 表示“绕这根轴转多少弧度”。
> - **$\exp([\delta\boldsymbol{\theta}]_\times)$（指数映射 / Rodrigues 公式）**：把上面那个 3 维的“转轴 + 小角度”严格转换成一个合法的 $3 \times 3$ 旋转矩阵。
> - **左乘更新**：用这个微小旋转矩阵去乘 $R_{\text{old}}$，得到的 $R_{\text{new}}$ **永远严格落在 $SO(3)$ 内**，不会变形。

### 5.2 Levenberg-Marquardt (LM) 迭代流程

优化器重复下面 4 步，直到损失不再明显下降：

1. **求雅可比矩阵（算灵敏度）**：在当前 $(R, \mathbf{t})$ 处，计算每个归一化残差 $\tilde{r}_i = r_i / \sigma_i$ 对 6 维增量 $\boldsymbol{\xi}$ 的偏导数（实际写代码时 Ceres 的自动微分会自动帮你算，不需要手推）：
   $$
   J_i = \left. \frac{\partial \tilde{r}_i}{\partial \boldsymbol{\xi}} \right|_{\boldsymbol{\xi}=\mathbf{0}} \in \mathbb{R}^{1 \times 6}
   $$
2. **解增量方程（算下一步往哪走）**：根据鲁棒核得到每条残差的权重 $w_i = \rho'(\tilde{r}_i^2)$，解一个 $6 \times 6$ 的线性方程组求出最优增量 $\boldsymbol{\xi}$：
   $$
   \left( \sum_{i=1}^{N} w_i\, J_i^\top J_i + \lambda I \right) \boldsymbol{\xi} = - \sum_{i=1}^{N} w_i\, J_i^\top \tilde{r}_i
   $$
3. **更新参数**：如果新参数确实让总损失变小了，就接受更新并减小阻尼 $\lambda$（大胆走）；如果损失反而变大了，就拒绝这次更新并增大阻尼 $\lambda$（步子迈小点重试）。
4. **收敛退出**：当增量 $\|\boldsymbol{\xi}\|$ 或损失变化小于设定阈值时停止。

> ### 🃏 知识小卡片 7：用“蒙眼下山”理解雅可比 $J$ 和 LM 算法
>
> 把总损失 $L(R, \mathbf{t})$ 想象成一座山谷，你站在半山腰（旧标定值），目标是走到谷底（误差最小的真实外参）：
>
> - **雅可比矩阵 $J_i$**：相当于用脚探一探四周的坡度——“把旋转往左拧 0.01 度，残差是变大还是变小？变多少？”
> - **正规方程（$J^\top J\,\boldsymbol{\xi} = -J^\top \tilde{r}$）**：把几百个点的坡度信息综合起来，用一条二次曲线近似脚下的地形，一步算出**预测的谷底位置**（Gauss-Newton 步）。
> - **阻尼系数 $\lambda$**：如果地形弯曲很厉害，一步跨太大可能会跨过头甚至跑到对面山坡上去。加上 $\lambda I$ 就像系上一根安全绳：$\lambda$ 大时步子小而稳（类似梯度下降），$\lambda$ 小时步子大而快（接近 Gauss-Newton）。这就是工程上最常用的 **Levenberg-Marquardt (LM)** 算法。

---

## 6. 关键限制：为什么单靠极线残差定不出基线长度 $\|\mathbf{t}\|$？

把平移向量 $\mathbf{t}$ 整体放大任意正倍数 $s > 0$（比如把 10 cm 改成 20 cm）：

$$
\mathbf{t}' = s\,\mathbf{t} \quad \Longrightarrow \quad E' = [s\mathbf{t}]_\times R = sE
$$

代入 Sampson 残差公式，分子和分母同时乘以 $s$，直接约掉了：

$$
r_i(R, s\mathbf{t})
= \frac{\mathbf{x}_{R,i}^\top (sE)\mathbf{x}_{L,i}}{\sqrt{(s a_R)^2 + (s b_R)^2 + (s a_L)^2 + (s b_L)^2}}
= \frac{s}{s}\, r_i(R, \mathbf{t}) = r_i(R, \mathbf{t})
$$

> ### 🃏 知识小卡片 8：小人国 vs 巨人国（尺度不可观测）
>
> 想象把整个世界（包括两个相机的间距、以及房间里所有物体的大小和距离）同时放大 2 倍，拍出来的左右照片会**一模一样**。
>
> 反映在数学上就是：无论基线长度 $\|\mathbf{t}\|$ 是 0.1 米还是 0.2 米，Sampson 极线残差**完全不变**，对 $\|\mathbf{t}\|$ 的导数恒为 $0$。
>
> 因此：
> - **极线残差能约束**：相对旋转 $R$（3 个自由度）+ 平移**方向** $\hat{\mathbf{t}} = \mathbf{t}/\|\mathbf{t}\|$（2 个自由度），共 5 个自由度。
> - **极线残差定不出的**：平移的**真实长度（基线尺度）** $\|\mathbf{t}\|$（第 6 个自由度）。

---

## 7. 最终拼图：如何结合标定板联合优化完整的 $(R, \mathbf{t})$？

在[双目动态重标定方案](./双目动态重标定方案.md)中，我们把**自然场景极线残差**和**机械臂标定板重投影残差**放进同一个优化目标中联合求解：

$$
L_{\text{total}}(R, \mathbf{t}, \dots) = L_{\text{board}}(R, \mathbf{t}, \dots) + L_{\text{epi}}(R, \mathbf{t}) + L_{\text{prior}}
$$

其中标定板重投影损失 $L_{\text{board}}$ 利用了已知尺寸的 ChArUco 角点 $\mathbf{p}_B(j)$ 和机械臂提供的末端位姿 $T_{W\leftarrow F}(k)$：

$$
\mathbf{p}_L(k,j) = T_{L\leftarrow W}\,T_{W\leftarrow F}(k)\,T_{F\leftarrow B}\,\mathbf{p}_B(j), \qquad
\mathbf{p}_R(k,j) = R\,\mathbf{p}_L(k,j) + \mathbf{t}
$$

$$
L_{\text{board}} = \sum_{k,j} \rho\!\left( \left\| \frac{\mathbf{u}_{L,k,j}^{\text{obs}} - \pi_L(\mathbf{p}_L(k,j))}{\sigma_{\text{board}}} \right\|^2 \right)
+ \sum_{k,j} \rho\!\left( \left\| \frac{\mathbf{u}_{R,k,j}^{\text{obs}} - \pi_R(\mathbf{p}_R(k,j))}{\sigma_{\text{board}}} \right\|^2 \right)
$$

两项残差在同一个求解器里各司其职、完美互补：

| 残差项 | 提供什么信息 | 优点与互补作用 |
|---|---|---|
| **$L_{\text{epi}}$（自然场景极线残差）** | $R$（3 自由度）+ 平移方向 $\hat{\mathbf{t}}$（2 自由度） | 覆盖画面广、样本量大，强约束相对朝向与极线对齐 |
| **$L_{\text{board}}$（标定板重投影残差）** | $R$、$\hat{\mathbf{t}}$ 以及 **基线长度 $\|\mathbf{t}\|$**（完整 6 自由度） | 由已知板尺寸与机械臂位姿提供绝对米制尺度，补上缺失的第 6 个自由度 |
| **$L_{\text{prior}}$（可选先验）** | 参数变动范围约束 | 仅在有独立测量或历史依据时使用，防止采样不足时发散 |

这样就能在**不强行固定三维光心或基线长度**的前提下，同时求得精确且具有真实物理尺度的双目外参 $(R, \mathbf{t})$。

---

## 附录：符号速查表

| 符号 | 含义 | 维度 / 单位 |
|---|---|---|
| $\mathbf{p}_L, \mathbf{p}_R$ | 三维空间点在左、右相机坐标系下的坐标 | $3 \times 1$，米 |
| $\mathbf{x}_L, \mathbf{x}_R$ | 去畸变后的归一化齐次图像坐标 $[x, y, 1]^\top$ | $3 \times 1$，无量纲 |
| $\mathbf{u}^{\text{obs}}$ | 图像上实际检测到的角点像素坐标 $[u, v]^\top$ | $2 \times 1$，像素 |
| $\pi_L(\cdot), \pi_R(\cdot)$ | 左、右相机的三维到二维投影函数（含内参与畸变） | $\mathbb{R}^3 \to \mathbb{R}^2$ |
| $R$（即 $R_{R\leftarrow L}$） | 左相机到右相机的相对旋转矩阵，属于 $SO(3)$ | $3 \times 3$，无量纲 |
| $\mathbf{t}$（即 $\mathbf{t}_{R\leftarrow L}$） | 左相机到右相机的相对平移向量 | $3 \times 1$，米 |
| $[\mathbf{t}]_\times$ | 向量 $\mathbf{t}$ 对应的反对称矩阵（等价于左叉乘 $\mathbf{t}$） | $3 \times 3$ |
| $E$ | 本质矩阵，$E = [\mathbf{t}]_\times R$ | $3 \times 3$ |
| $\mathbf{l}_R, \mathbf{l}_L$ | 左点在右图对应的极线、右点在左图对应的极线 | $3 \times 1$ |
| $r_i$ | 第 $i$ 对匹配点的带符号一阶 Sampson 极线残差 | 标量 |
| $\sigma_i$ | 观测噪声标准差，用于归一化不同量纲的残差 | 标量 |
| $\rho(\cdot)$ | 鲁棒核函数（如 Huber / Cauchy），抑制误匹配外点 | $\mathbb{R} \to \mathbb{R}$ |
| $\delta\boldsymbol{\theta}, \delta\mathbf{t}$ | 每次迭代的微小旋转向量增量和平移增量 | 各 $3 \times 1$ |
| $J_i$ | 第 $i$ 条残差对 6 维增量的雅可比矩阵（梯度/灵敏度） | $1 \times 6$ |
| $\lambda$ | LM 算法的阻尼系数，控制迭代步长与稳定性 | 标量（$>0$） |
