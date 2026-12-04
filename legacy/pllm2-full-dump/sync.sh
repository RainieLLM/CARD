#!/usr/bin/env bash
set -euo pipefail

echo "==============================="
echo "🚀 FULL SYNC PLLM2.0 → HuggingFace (当前目录就是仓库)"
echo "==============================="
echo "PWD: $(pwd)"
echo ""

# 0. 检查是不是 git 仓库
if [ ! -d ".git" ]; then
  echo "❌ 当前目录不是 git 仓库"
  exit 1
fi

# 1. 保存本地未提交改动
if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "👉 有未提交更改 → 先自动保存"
  git add -A || true
  git commit -m "auto-save-before-sync-$(date +%F-%H%M%S)" || true
  echo ""
fi

# 2. 拉远端最新
echo "👉 [1] git pull --rebase"
git pull --rebase || true
echo ""

# 3. 配置 Git LFS 追踪所有大文件类型（包含 PNG：全量发布图片但走 LFS）
echo "👉 [3] Git LFS track 大文件类型（包含 PNG）"
git lfs track "*.pt" "*.bin" "*.arrow" "*.json" "*.jsonl" "*.ckpt" "*.pth" "*.npy" "*.safetensors" "*.png" "*optimizer.pt" "*scheduler.pt" || true
git add .gitattributes
echo ""

# 4. （已取消）清理 hf_ Token
echo "👉 [4] 跳过 hf_ Token 清理（已禁用）"
echo ""

# 5. 补救：如果之前把 PNG 从 index 里 rm --cached 过，这里重新 add 回来（用 xargs 一次性 add，避免 while 卡住）
echo "👉 [5] 重新加入 PNG 到 Git（防止之前 rm --cached 过）"
git add -A

UNTRACKED_PNGS="$(git ls-files -o --exclude-standard | grep -E '\.png$' || true)"
if [ -n "${UNTRACKED_PNGS}" ]; then
  # 一次性 add，避免逐个文件 while 循环看起来“卡住”
  echo "$UNTRACKED_PNGS" | xargs -r git add -- || true
fi
echo ""

# 6. 最后一次全量 add
echo "👉 [6] git add -A"
git add -A
echo ""

# 7. 提交
MSG="FULL SYNC at $(date +%F-%H%M%S)"
echo "👉 [7] git commit: $MSG"
git commit -m "$MSG" || true
echo ""

# 8. 推送
echo "👉 [8] git push"
git push

echo ""
echo "🎉 DONE: 所有文件已推送到 HuggingFace（包含 PNG）"
echo "==============================="
