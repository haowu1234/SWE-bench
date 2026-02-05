#!/bin/bash
#
# SWE-bench vLLM-SR 评测脚本
#
# 用法:
#   ./scripts/run_vllm_sr.sh              # 使用 vLLM-SR 路由
#   ./scripts/run_vllm_sr.sh --direct     # 直接使用 vLLM (无路由)
#   ./scripts/run_vllm_sr.sh --model DeepSeek-V3.2  # 指定模型
#
# 环境变量:
#   VLLM_SR_BASE_URL: vLLM-SR 服务地址 (默认: http://localhost:8899)
#   VLLM_API_BASE_URL: vLLM 直连地址 (默认: http://localhost:8002)
#

set -e

# 默认配置
MODEL="vLLM-SR-MoM"
BASE_URL="${VLLM_SR_BASE_URL:-http://localhost:8899}"
DATASET="princeton-nlp/SWE-bench_Lite"
SPLIT="test"
OUTPUT_DIR="./outputs"
CONCURRENCY=8
TEMPERATURE=0.2
TOP_P=0.95
MAX_TOKENS=8192
TIMEOUT=600

# 解析参数
DIRECT_MODE=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --direct)
            DIRECT_MODE=true
            BASE_URL="${VLLM_API_BASE_URL:-http://localhost:8002}"
            shift
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --split)
            SPLIT="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --concurrency)
            CONCURRENCY="$2"
            shift 2
            ;;
        --temperature)
            TEMPERATURE="$2"
            shift 2
            ;;
        --base-url)
            BASE_URL="$2"
            shift 2
            ;;
        --help|-h)
            echo "用法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --direct          使用直连 vLLM，不经过语义路由"
            echo "  --model NAME      指定模型名称 (默认: vLLM-SR-MoM)"
            echo "  --dataset PATH    数据集路径 (默认: princeton-nlp/SWE-bench_Lite)"
            echo "  --split NAME      数据集分片 (默认: test)"
            echo "  --output-dir DIR  输出目录 (默认: ./outputs)"
            echo "  --concurrency N   并发数 (默认: 8)"
            echo "  --temperature T   温度 (默认: 0.2)"
            echo "  --base-url URL    服务地址"
            echo ""
            echo "可用模型:"
            echo "  vLLM-SR-MoM           语义路由 (自动选择最佳模型)"
            echo "  openai/gpt-oss-120b   GPT-OSS-120B"
            echo "  DeepSeek-V3.2         DeepSeek V3.2"
            echo "  Qwen/Qwen3-235B       Qwen3 235B"
            echo "  GLM-4.7               GLM 4.7"
            echo "  Kimi-K2-Thinking      Kimi K2 Thinking"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "SWE-bench vLLM-SR 评测"
echo "=========================================="
echo "模型: $MODEL"
echo "模式: $([ "$DIRECT_MODE" = true ] && echo '直连 vLLM' || echo 'vLLM-SR 路由')"
echo "服务地址: $BASE_URL"
echo "数据集: $DATASET"
echo "输出目录: $OUTPUT_DIR"
echo "并发数: $CONCURRENCY"
echo "=========================================="

# 检查服务可用性
echo "检查服务可用性..."
if ! curl -s --connect-timeout 5 "${BASE_URL}/v1/models" > /dev/null 2>&1; then
    echo "⚠️  警告: 无法连接到服务 ${BASE_URL}"
    echo "请确保 vLLM 服务已启动"
    read -p "是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 运行推理
echo ""
echo "开始推理..."
python -m swebench.inference.run_vllm_sr \
    --dataset_name_or_path "$DATASET" \
    --split "$SPLIT" \
    --model "$MODEL" \
    --output_dir "$OUTPUT_DIR" \
    --base_url "$BASE_URL" \
    --temperature "$TEMPERATURE" \
    --top_p "$TOP_P" \
    --max_tokens "$MAX_TOKENS" \
    --concurrency "$CONCURRENCY" \
    --timeout "$TIMEOUT"

echo ""
echo "推理完成!"

# 分析结果
echo ""
echo "分析结果..."
RESULT_FILE=$(ls -t "$OUTPUT_DIR"/*.jsonl 2>/dev/null | head -1)
if [ -n "$RESULT_FILE" ]; then
    python -m swebench.analysis.analyze_results --file "$RESULT_FILE"
else
    echo "⚠️  未找到结果文件"
fi

echo ""
echo "=========================================="
echo "下一步: 运行评测"
echo "=========================================="
echo "python -m swebench.harness.run_evaluation \\"
echo "    --dataset_name $DATASET \\"
echo "    --split $SPLIT \\"
echo "    --predictions_path $RESULT_FILE \\"
echo "    --max_workers 4 \\"
echo "    --run_id ${MODEL//\//__}"
