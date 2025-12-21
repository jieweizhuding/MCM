# example_usage.py - 使用示例
import json
import time
from module import MoisturePredictor


def main():
    # 1. 初始化预测器
    predictor = MoisturePredictor()
    print(f"模型加载完成，特征数: {len(predictor.feature_names)}")

    # 2. 模拟实时数据流
    sample_data = [
        {
            '一混加水流量': 16.98, '混匀矿': 489.41, '铁精矿': 0.0,
            '焦炭': 0.0, '煤粉': 25.68, '石灰石': 12.43,
            '白云石': 19.57, '返矿': 183.6, '粉尘': 0.0,
            '生石灰': 28.95
        },
        {
            '一混加水流量': 17.05, '混匀矿': 477.42, '铁精矿': 0.0,
            '焦炭': 0.0, '煤粉': 26.01, '石灰石': 12.73,
            '白云石': 20.48, '返矿': 183.69, '粉尘': 6.82,
            '生石灰': 29.58
        }
    ]

    # 3. 单次预测
    print("\n单次预测示例:")
    result = predictor.predict(sample_data[0])
    print(f"输入: {json.dumps(sample_data[0], indent=2)}")
    print(f"预测含水量: {result['moisture_content']}")
    print(f"置信度: {result['confidence']}")

    # 4. 批量预测
    print("\n批量预测示例:")
    batch_results = predictor.batch_predict(sample_data)
    for i, result in enumerate(batch_results):
        print(f"样本{i + 1}: 含水量={result['moisture_content']}, 置信度={result['confidence']}")

    # 5. 性能测试
    print("\n性能测试:")
    start_time = time.time()
    for _ in range(100):
        predictor.predict(sample_data[0])
    elapsed = time.time() - start_time
    print(f"100次预测耗时: {elapsed:.3f}秒")
    print(f"平均单次预测耗时: {elapsed / 100 * 1000:.2f}毫秒")


if __name__ == "__main__":
    main()