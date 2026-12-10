import csv
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

# 打开输入文件并创建csv.reader对象
semantic_cls = pipeline(Tasks.text_classification, 'StructBert_finetuned')
with open('2017-22_bePredicted.csv', 'r',encoding='utf-8') as input_file:
    csv_reader = csv.reader(input_file)

    # 获取表头和"answer"列的索引
    header = next(csv_reader)
    answer_index = header.index('answer')

    # 创建一个空列表来存储处理后的答案
    processed_answers = []
    # 遍历每一行，处理"answer"列的值
    for row in csv_reader:
        answer = row[answer_index]
        string = str(semantic_cls(input=answer))
        processed_answers.append(string)
        print(len(processed_answers))

# 将处理后的答案写入新的CSV文件
with open('2017-22_structbert_finetuned_Prediction.csv', 'w', newline='') as output_file:
    csv_writer = csv.writer(output_file)
    csv_writer.writerow(['Prediction Answer'])  # 写入表头
    csv_writer.writerows([[answer] for answer in processed_answers])  # 写入处理后的答案