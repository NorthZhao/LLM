# LLM 透视仪：Attention 注意力机制与温度采样实验室

> 纯前端 · 零后端 · 零依赖 · 零外部资源 · 无需任何 API Key
> 亲眼看见 Self-Attention 的注意力光束如何流动，亲手调 Temperature / Top-P / Top-K 看大模型怎么"掷骰子"。

## ✨ 功能一览

| 模块 | 亮点 |
| --- | --- |
| ① 自注意力透视 | 4 组经典例句；**「累 ⇄ 宽」一键对比**，看「它」的光束从「动物」跳到「马路」；发光贝塞尔弧线（粗细 / 亮度 / 发光 ∝ 权重）+ 百分比标注；3 个注意力头平滑过渡；N×N 热力图双向联动；「数学原理一步步看」面板展示真实的 `q·k → ÷√d → Softmax` |
| ② 采样实验室 | 3 个场景 × 12 个候选词（常规 / 有趣 / 离谱），3 步连续续写分支；Temperature / Top-P / Top-K 实时滑块 + 3 个预设；被截断词实时变灰加删除线；**概率轮盘扫光动画**按真实分布抽词并飞入上文；「连抽 10 次」统计直方图（附理论概率刻度） |
| ③ 录屏演示模式 | 顶部 🎬 按钮一键隐藏说明文字、放大主角元素、居中留白；`F` 全屏 |

快捷键：`F` 全屏 · `1` / `2` 切换模块 · `Space` 采样（采样实验室内）

## 🚀 本地启动 / 预览

项目使用原生 ES Module，浏览器出于安全限制**不允许以 `file://` 直接双击打开**，需要任意一个静态服务器：

```bash
python3 -m http.server 8000
```

然后浏览器打开 <http://localhost:8000>。

（Windows 上若无 `python3` 命令可用 `py -m http.server 8000`；或 `npx serve .`。）

## 🧪 数学自检

```bash
npm test
```

零依赖（Node ≥ 18 自带 `node:test`），覆盖：

- 全部候选集合 × 全参数网格（T 0.1–2.0 步长 0.05 × Top-P 0.10–1.00 步长 0.01 × Top-K 1–12，共 638,820 组）：最终概率之和恒为 100%、无 NaN、至少保留 1 个词；
- 边界值 `T=0.1` / `Top-K=1` / `Top-P=0.1`；
- Top-P 语义（最小的累计概率 ≥ P 的集合，含浮点边界）；
- 轮盘采样落点与概率区间一一对应；
- 注意力矩阵每行和为 1，且构造出的 Q / K 满足 `q·k/√d` 精确复现打分。

## 🌐 部署到 GitHub Pages（3 步）

1. 在 GitHub 新建仓库，把本目录全部文件推送到 `main` 分支：
   ```bash
   git init && git add . && git commit -m "init" && git branch -M main
   git remote add origin https://github.com/<你的用户名>/<仓库名>.git && git push -u origin main
   ```
2. 打开仓库 **Settings → Pages**，Source 选 **Deploy from a branch**，Branch 选 `main` / `/(root)`，保存。
3. 等待约 1 分钟，访问 `https://<你的用户名>.github.io/<仓库名>/` 即可。（已附带 `.nojekyll`，所有路径均为相对路径。）

**Cloudflare Pages**：连接该仓库，Framework preset 选 `None`，Build command 留空，Output directory 填 `/`，部署即可。

## 📁 目录结构

```
├── index.html                 页面骨架（两大模块 + 录屏模式）
├── css/style.css              深空科技风样式、玻璃拟态、录屏模式
├── js/
│   ├── main.js                入口：Tab 切换、录屏模式、全屏、快捷键
│   ├── lib/
│   │   ├── math.js            Softmax / 温度 / Top-K / Top-P / 轮盘采样 / Q·K 构造
│   │   └── anim.js            rAF 补间与缓动
│   ├── data/
│   │   ├── attention-data.js  例句、注意力头、打分矩阵生成
│   │   └── sampling-data.js   场景、候选词 logits、续写分支、预设
│   └── modules/
│       ├── attention.js       模块 1：弧线 / 热力图 / 数学面板
│       └── sampling.js        模块 2：柱状图 / 轮盘 / 直方图 / 续写
└── tests/math.test.js         数学自检
```

## 📐 计算流程（严格实现）

```
采样：  zᵢ / T  →  Softmax（减最大值，数值稳定）  →  Top-K  →  Top-P（在 Top-K 重归一化分布上累加）  →  重新归一化  →  u~U[0,1) 轮盘取词
注意力：S = q·k / √d   →   逐行 Softmax   →   α（每行和 = 1）
```

> ⓘ 为便于直观理解，注意力权重与候选词分布为教学演示用真实感模拟数据；核心计算公式（Softmax / Temperature / Top-P / Top-K）均为严格数学实现。
