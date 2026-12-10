import pandas as pd
from openpyxl import load_workbook
# 读取原始Excel文件
original_file = '2017-22_be_get_tone.xlsx'
sheet_name_to_split = 'Sheet1'  # 要拆分的工作表名称
# 使用pandas读取工作表
df = pd.read_excel(original_file, sheet_name=sheet_name_to_split, engine='openpyxl')
# 假设你根据某列的值（例如'group_column'）来拆分工作表
# 也可以根据需要使用其他逻辑，比如按行数拆分
groups = df['name'].unique()
# 加载已存在的Excel文件以添加新的工作表（将副本里面原来的表保存，否则原有表内容消失，只有新保存的df）
book = load_workbook(original_file)
writer = pd.ExcelWriter(original_file, engine='openpyxl')
writer.book = book
# 遍历每个组并将数据写入新的工作表
indices = []
values = []
names = []
for group in groups:
    # 筛选数据
    sub_df = df[df['name'] == group]
    result = sub_df.groupby('year').apply(
        lambda group: (group['label'].sum() - (group['label'].count() - group['label'].sum())) / group['label'].count())

    for i in list(result.index):
        indices.append(i)
    for j in list(result.values):
        values.append(j)
    for k in range(len(list(result.index))):
        names.append(group)

    # 创建新的DataFrame
print(names)
print(len(names))
print(indices)
print(len(indices))
print(values)
print(len(values))
new_df = pd.DataFrame({
        'name':names,
        'ToneYear': indices,
        'ToneValues': values
})
new_df.to_excel(writer, sheet_name='tone', index=False)
# 保存Excel文件
writer.save()