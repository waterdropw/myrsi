#!/usr/bin/env bash
# M21.1 蒸馏延迟重试：等网关恢复后自动重跑（每 10 分钟探测，最多 6 次）
cd /Users/weixiaobin/repos/xbw/rsi
LOG=runs/batch/distill_retry.log
for i in 1 2 3 4 5 6; do
  sleep 600
  OK=$(.venv/bin/python -c "
import httpx
from rsi.llm.provider import load_config
cfg = load_config()
try:
    r = httpx.post(f'{cfg.base_url}/{cfg.messages_path}',
        headers={'anthropic-version': '2023-06-01', 'Authorization': f'Bearer {cfg.auth_token}', **cfg.extra_headers},
        json={'model': cfg.role_models['small_fast'], 'max_tokens': 16,
              'messages': [{'role': 'user', 'content': 'ok'}]}, timeout=20)
    print('yes' if r.status_code == 200 else 'no')
except Exception:
    print('no')" 2>/dev/null)
  echo "第 $i 次探测 $(date +%H:%M:%S): 网关=$OK" >> "$LOG"
  if [ "$OK" = "yes" ]; then
    echo "== 网关恢复，重跑蒸馏 $(date +%H:%M:%S) ==" >> "$LOG"
    .venv/bin/python -u -m rsi.cli distill-transcripts --min-group 20 --max-groups 6 >> runs/batch/distill_smoke.log 2>&1
    echo "== 重跑完成 $(date +%H:%M:%S) ==" >> "$LOG"
    exit 0
  fi
done
echo "== 6 次探测均失败，放弃本轮 ==" >> "$LOG"
