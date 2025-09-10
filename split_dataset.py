import os
from datasets import load_dataset

# --- 1. 请在这里配置您的本地文件路径 ---
local_file_path = '/home/wangchao/107552401627/esm_code/datasets/school_math_0.25M/school_math_0.25M.jsonl'


# --- 2. 定义处理参数 ---
num_samples_to_take = 5000
test_split_ratio = 0.2
random_seed = 42

# --- 检查文件是否存在 ---
if not os.path.exists(local_file_path):
    print(f"错误: 文件未找到，请检查路径是否正确: {local_file_path}")
    exit()

print(f"正在从本地文件加载数据集: {local_file_path}...")

# --- 3. 加载本地 JSONL 文件 ---
try:
    full_dataset = load_dataset('json', data_files=local_file_path, split='train')
    print(f"数据集加载成功! 原始数据集信息:\n{full_dataset}")
    print("-" * 50)
except Exception as e:
    print(f"加载文件时出错: {e}")
    exit()


# --- 4. 截取前 5000 条数据 ---
if len(full_dataset) >= num_samples_to_take:
    subset_dataset = full_dataset.select(range(num_samples_to_take))
    print(f"已成功截取前 {num_samples_to_take} 条数据。")
    print(f"子集信息:\n{subset_dataset}")
else:
    print(f"警告: 数据集总数 ({len(full_dataset)}) 小于 {num_samples_to_take}，将使用所有数据。")
    subset_dataset = full_dataset
print("-" * 50)


# --- 5. 按照 8:2 比例划分训练集和测试集 ---
split_dataset_dict = subset_dataset.train_test_split(
    test_size=test_split_ratio,
    shuffle=True,
    seed=random_seed
)
print("数据划分完成!")
print(f"划分后的数据集结构:\n{split_dataset_dict}")
print("-" * 50)


# --- 6. 将结果保存到文件 ---
# 获取原始文件所在的目录
output_directory = os.path.dirname(local_file_path)
# 如果路径只是一个文件名（不在任何文件夹下），则目录为空，我们将其设置为当前目录
if not output_directory:
    output_directory = '.'

# 定义输出文件的完整路径
train_output_path = os.path.join(output_directory, 'train.jsonl')
test_output_path = os.path.join(output_directory, 'test.jsonl')

# 从划分结果中获取训练集和测试集
train_set = split_dataset_dict['train']
test_set = split_dataset_dict['test']

# 使用 to_json 方法保存为 jsonl 文件
print("正在保存处理后的文件...")
train_set.to_json(train_output_path, lines=True, force_ascii=False)
print(f"训练集已保存到: {train_output_path}")

test_set.to_json(test_output_path, lines=True, force_ascii=False)
print(f"测试集已保存到: {test_output_path}")

print("\n处理完成！")