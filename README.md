# 非均匀模型压缩方法(Nonuniform Model Folding)

<div align="center">
  
  <img src="docs/overview.png" width="800" alt="Nonuniform Model Folding Overview" style="border-radius: 5%;"><br />
  
<a href="#简介">🎉 简介</a> | <a href="#环境安装">⚙️ 环境安装</a> | <a href="#使用方法">📂 使用方法</a> | <a href="#脚本说明">🔄 脚本说明</a> | 

</div>

## 简介

不同于将各层视为同等可压缩对象的传统折叠思路，本项目实现了非均匀模型折叠算法，本文通过通道权重统计特征刻画可折叠单元的结构相似性，并综合有效秩、平均余弦相似度、奇异值能量集中度和层级位置惩罚构造可折叠性评分，从而在全局参数预算约束下实现层级自适应的非均匀压缩率分配，在保持模型性能的同时实现更高的压缩比。

## 环境安装

### 创建环境并安装依赖

```bash
# 创建conda环境
conda create -n nonuniform_model_folding python=3.9
conda activate nonuniform_model_folding

# 安装依赖
pip install -r requirements.txt
```




## 使用方法

### 基本用法


### 参数说明

- `--model`: 模型名称，支持 llama_2_7b_hf, qwen2_5_7b_hf 等
- `--model_perm_config_path`: 模型配置文件路径
- `--pr`: 全局压缩率 (0~1)，例如 0.1 表示压缩10%
- `--auto_recipe`: 启用非均匀压缩策略
- `--uniform_recipe`: 启用均匀压缩策略
- `--zero_shot_eval`: 启用零样本评估
- `--goemotions_eval`: 启用情感计算能力评估
- `--repair`: 后处理修复策略，如 output_energy_compensation


## 脚本说明

项目提供了多个预配置的脚本用于不同模型的压缩实验：

### 1. Llama2-7B 非均匀压缩脚本
**文件**: `Scripts/llama2-7b-nonuniform.sh`

该脚本执行Llama2-7B模型的非均匀压缩，分别测试0%, 10%, 20%三种压缩率：



**执行方式**:
```bash
cd Scripts
chmod +x llama2-7b-nonuniform.sh
./llama2-7b-nonuniform.sh
```

### 2. Llama2-7B 均匀压缩脚本
**文件**: `Scripts/llama2-7b-uniform.sh`

该脚本执行Llama2-7B模型的均匀压缩，测试约12%和24%两种压缩率：



**执行方式**:
```bash
cd Scripts
chmod +x llama2-7b-uniform.sh
./llama2-7b-uniform.sh
```

### 3. Qwen2.5-7B 均匀压缩脚本
**文件**: `Scripts/qwen2.5-7b-uniform.sh`

该脚本执行Qwen2.5-7B模型的均匀压缩，测试约12%和24%两种压缩率：


**执行方式**:
```bash
cd Scripts
chmod +x qwen2.5-7b-uniform.sh
./qwen2.5-7b-uniform.sh
```

### 4. 其他脚本

- `Scripts/llama2-7b-uniform-raw-weight.sh`: Llama2-7B均匀压缩（使用原始权重）
- `Scripts/qwen2.5-7b-uniform-raw-weight.sh`: Qwen2.5-7B均匀压缩（使用原始权重）

