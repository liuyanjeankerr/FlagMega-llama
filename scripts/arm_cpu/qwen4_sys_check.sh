#!/bin/bash
# Read-only snapshot of the board state that bounds Qwen4 decode bandwidth:
# DDR devfreq, CPU freq, cpuidle states, memory headroom, THP, filesystems.
# Changes nothing. Usage: qwen4_sys_check.sh [RDATA_PATH] [GGUF_PATH] > sys.txt
set -u
RDATA=${1:-$HOME/qwen4-work/ggml4k9/decode/artifact/assets/rdata.bin}
GGUF=${2:-$HOME/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf}
CORES="0 1 6 7 8 9 10 11"

sec() { echo; echo "== $*"; }
show() { [ -r "$1" ] && printf '%-60s %s\n' "$1" "$(tr '\n' ' ' < "$1")"; }

sec "kernel"; uname -a; cat /proc/cmdline

sec "devfreq (DDR/DMC/interconnect)"
if ls /sys/class/devfreq/ >/dev/null 2>&1 && [ -n "$(ls /sys/class/devfreq/)" ]; then
  for d in /sys/class/devfreq/*; do
    echo "-- $d ($(cat $d/name 2>/dev/null))"
    for f in governor cur_freq min_freq max_freq available_frequencies available_governors polling_interval; do
      show "$d/$f"
    done
    show "$d/trans_stat" >/dev/null 2>&1 && head -5 "$d/trans_stat" 2>/dev/null
  done
else
  echo "no /sys/class/devfreq entries"
fi
grep -il "dmc\|ddr\|dram\|memory" /sys/kernel/debug/clk/clk_summary 2>/dev/null | head -1 >/dev/null && \
  echo "(clk_summary readable; run as root to grep ddr clocks)"

sec "cpufreq (big cores)"
for c in $CORES; do
  p=/sys/devices/system/cpu/cpu$c/cpufreq
  printf 'cpu%-3s gov=%s cur=%s min=%s max=%s\n' $c "$(cat $p/scaling_governor 2>/dev/null)" \
    "$(cat $p/scaling_cur_freq 2>/dev/null)" "$(cat $p/scaling_min_freq 2>/dev/null)" "$(cat $p/scaling_max_freq 2>/dev/null)"
done

sec "cpuidle (cpu0 and cpu6 as samples)"
show /sys/devices/system/cpu/cpuidle/current_driver
show /sys/devices/system/cpu/cpuidle/current_governor_ro
show /sys/devices/system/cpu/cpuidle/current_governor
for c in 0 6; do
  for s in /sys/devices/system/cpu/cpu$c/cpuidle/state*; do
    [ -d "$s" ] || continue
    printf 'cpu%s %s name=%s latency_us=%s residency_us=%s disable=%s usage=%s time_us=%s\n' $c "$(basename $s)" \
      "$(cat $s/name)" "$(cat $s/latency)" "$(cat $s/residency)" "$(cat $s/disable)" "$(cat $s/usage)" "$(cat $s/time)"
  done
done

sec "memory"
free -m
grep -E 'MemTotal|MemFree|MemAvailable|^Cached|Active\(file\)|Inactive\(file\)|AnonPages|Mlocked|Unevictable|Shmem:|SwapTotal|SwapFree|AnonHugePages|FilePmdMapped|HugePages_Total|Hugepagesize' /proc/meminfo
for f in swappiness vfs_cache_pressure min_free_kbytes watermark_scale_factor dirty_ratio page-cluster; do
  printf 'vm.%-24s %s\n' $f "$(cat /proc/sys/vm/$f 2>/dev/null)"
done
swapon --show 2>/dev/null
ls /sys/block | grep -i zram && echo "(zram present)"

sec "THP / timer slack"
for f in enabled defrag shmem_enabled khugepaged/defrag; do show /sys/kernel/mm/transparent_hugepage/$f; done
grep -E 'READ_ONLY_THP_FOR_FS|TRANSPARENT_HUGEPAGE|ARM64_64K_PAGES|ARM64_4K_PAGES' /boot/config-$(uname -r) 2>/dev/null
echo "timerslack_ns(self)=$(cat /proc/self/timerslack_ns 2>/dev/null)"

sec "filesystems (large-folio candidates: xfs)"
grep -wE 'xfs|ext4|btrfs|tmpfs' /proc/filesystems
modinfo xfs >/dev/null 2>&1 && echo "xfs module available" || echo "xfs module not found (may be built-in, see above)"
for f in "$RDATA" "$GGUF"; do
  if [ -e "$f" ]; then
    echo "$f: $(stat -c '%s bytes inode=%i links=%h' "$f"); fs=$(df -T "$f" | awk 'NR==2{print $2" "$1" free="$5}')"
  else
    echo "$f: missing"
  fi
done

sec "top resident processes (system headroom)"
ps -eo pid,rss,comm --sort=-rss | head -15
echo "running services: $(systemctl list-units --type=service --state=running --no-legend 2>/dev/null | wc -l)"
systemctl is-active display-manager gdm sddm lightdm 2>/dev/null | paste -sd' '

sec "thermal"
for z in /sys/class/thermal/thermal_zone*; do printf '%s %s %s\n' "$(basename $z)" "$(cat $z/type)" "$(cat $z/temp)"; done 2>/dev/null
