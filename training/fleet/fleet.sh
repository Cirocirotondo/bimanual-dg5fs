#!/usr/bin/env bash
# Trainings on the tars / case servers (rootless docker, one container per GPU)
# and on the UR5 PC (native, no docker, like the desktop). Port of
# simtoolreal_newton's tars_train.sh + tars_sync.sh. Run from bimanual-dg5fs/.
#
#   HOST=tars.inf.ethz.ch training/fleet/fleet.sh push                 # code, USDs, References -> ~/bimanual-dg5fs
#   training/fleet/fleet.sh stage <checkpoint.pt>                      # a seed checkpoint -> same path on the host
#   training/fleet/fleet.sh <gpu> supervise --run-name N --target T [--seed-checkpoint P] -- <train.py args>
#   training/fleet/fleet.sh <gpu> exec <command ...>                   # one-off job (evaluation)
#   training/fleet/fleet.sh status | log <container|run-name> [lines] | stop <container|run-name>
#   training/fleet/fleet.sh pull [run-dir-name]                        # light files (+ newest checkpoint) of the runs
#
# HOST defaults to tars.inf.ethz.ch; case.inf.ethz.ch is the other server; ur5
# (ssh alias, or ur5-case for the route via case) is the UR5 PC: GPU 0 only.
#
# Servers: the image is simtoolreal_newton's str_newton:v2, built from the same
# Isaac Lab commit and lock (deps/IsaacLab a8b4da3), so a checkpoint trained there
# loads here. The project is not in the image; the rsync mirror is bind-mounted
# and supervise_train.sh puts its packages on PYTHONPATH.
#
# UR5 PC: the robot's control PC, the user's processes must never be touched.
# push symlinks ~/bimanual-dg5fs/deps/IsaacLab to simtoolreal_newton's checkout
# (same commit; used read-only, never written) and refuses to leave < 10 GB free.
# One training at a time, at most 1024 envs, launched only on a GPU with
# <= 2 GB used; it runs under setsid (its own process group, pid in
# training/logs/queue/<run>.pid) and stop kills that group only.
set -eu

host="${HOST:-tars.inf.ethz.ch}"
short="$(cut -d. -f1 <<< "${host}")"
remote_root="bimanual-dg5fs"
workspace="/workspace/bimanual-dg5fs"
image="str_newton:v2"
prefix="bim_gpu"
ssh_opts=(-o BatchMode=yes -o ConnectTimeout=15)
repo="$(cd "$(dirname "$0")/../.." && pwd)"
native=0
case "${host}" in
  ur5|ur5-case) native=1; short=ur5 ;;
esac
ur5_isaaclab="/home/duplo/simtoolreal_newton/deps/IsaacLab"
min_free_gb=10
excludes=(--exclude ".git" --exclude "deps" --exclude "teleoperation" --exclude "training/logs"
          --exclude "__pycache__" --exclude "*.pyc" --exclude ".pytest_cache" --exclude "*.egg-info"
          --exclude ".warp_cache" --exclude ".venv")

if [ "${native}" = 1 ]; then
  remote() { ssh "${ssh_opts[@]}" "${host}" "$*"; }
else
  remote() { ssh "${ssh_opts[@]}" "${host}" "source ~/.docker_env.sh; $*"; }
fi

docker_run() {
  local name="$1" gpu="$2"; shift 2
  # One-off exec containers remove themselves; their output stays in the launch log.
  local rm=""
  case "${name}" in *_exec_*) rm="--rm" ;; esac
  local payload
  # Quoted once here, base64 through ssh and docker, decoded by bash in the container.
  payload="$(printf '%q ' "$@"; printf '>> training/logs/launch/%s.log 2>&1' "${name}")"
  payload="$(printf '%s' "${payload}" | base64 -w0)"
  remote "mkdir -p ${remote_root}/training/logs/launch ${remote_root}/.warp_cache && docker rm ${name} >/dev/null 2>&1; \
    docker run -d ${rm} --name ${name} \
      --runtime=nvidia --gpus device=${gpu} --ipc=host --ulimit stack=67108864 --ulimit core=0 --user root \
      -e TZ=Europe/Zurich -e NVIDIA_DISABLE_REQUIRE=1 -e FLEET_HOST=${short} \
      -v ~/${remote_root}:${workspace} \
      -v ~/${remote_root}/.warp_cache:/root/.cache/warp \
      -v /usr/share/zoneinfo:/usr/share/zoneinfo:ro \
      -w ${workspace} \
      ${image} bash -c 'echo ${payload} | base64 -d | bash'"
}

# Native counterpart of docker_run (UR5 PC): detached with setsid, so the job is
# the leader of its own process group; its pid (= the group id) goes to <pidfile>.
native_run() {
  local name="$1" pidfile="$2"; shift 2
  local payload
  payload="cd ~/${remote_root} && echo \$\$ > ${pidfile} && \
export PYTHONPATH=\$PWD/src:\$PWD/training PATH=\$PWD/deps/IsaacLab/.venv/bin:\$PATH \
TZ=Europe/Zurich PXR_WORK_THREAD_LIMIT=1 WARP_CACHE_PATH=\$PWD/.warp_cache FLEET_HOST=${short} && \
exec $(printf '%q ' "$@") >> training/logs/launch/${name}.log 2>&1"
  payload="$(printf '%s' "${payload}" | base64 -w0)"
  # Only the setsid command goes to the background, with every fd closed, so ssh returns.
  remote "mkdir -p ${remote_root}/training/logs/launch ${remote_root}/training/logs/queue ${remote_root}/.warp_cache && \
    { setsid nohup bash -c \"\$(echo ${payload} | base64 -d)\" < /dev/null > /dev/null 2>&1 & }"
}

# Our live supervisors on the UR5 PC: "<run> pid <pid>", one per line.
native_alive="cd ${remote_root} 2>/dev/null || exit 0; for f in training/logs/queue/*.pid; do [ -f \"\$f\" ] || continue; \
  p=\$(cat \"\$f\"); grep -qa supervise_train /proc/\$p/cmdline 2>/dev/null && echo \"\$(basename \"\$f\" .pid) pid \$p\"; done; true"

# A GPU is ours only if nobody (our containers, simtoolreal's, other users) uses it.
# The UR5 PC's display holds ~1 GB, so there the limit is 2 GB and none of our runs.
refuse_busy_gpu() {
  local used limit=1000
  [ "${native}" = 1 ] && limit=2048
  used="$(remote "nvidia-smi --id=${1} --query-gpu=memory.used --format=csv,noheader,nounits" | tr -d ' ')"
  if [ "${used}" -gt "${limit}" ]; then
    echo "GPU ${1} on ${host} is in use (${used} MiB):" >&2
    if [ "${native}" = 1 ]; then
      remote "nvidia-smi --id=${1} --query-compute-apps=pid,used_memory --format=csv" >&2
    else
      remote "docker ps --format '{{.Names}} {{.Status}}'; nvidia-smi --id=${1} --query-compute-apps=pid,used_memory --format=csv" >&2
    fi
    exit 1
  fi
  if [ "${native}" = 1 ]; then
    local ours
    ours="$(remote "${native_alive}")"
    if [ -n "${ours}" ]; then echo "one of our trainings already runs on ${host}: ${ours}" >&2; exit 1; fi
  fi
}

case "${1:-}" in
  push)
    cd "${repo}"
    remote "mkdir -p ${remote_root}/training/logs/queue ${remote_root}/training/logs/launch ${remote_root}/.warp_cache"
    if [ "${native}" = 1 ]; then
      # Upper bound of what the push adds (new or changed files) against the free space.
      add="$(rsync -an --stats --delete -e "ssh ${ssh_opts[*]}" "${excludes[@]}" ./ "${host}:${remote_root}/" 2>/dev/null \
             | sed -n 's/^Total transferred file size: \([0-9,]*\) bytes.*/\1/p' | tr -d ,)"
      avail="$(remote "df -B1 --output=avail ~ | tail -1" | tr -d ' ')"
      left_gb=$(( (avail - ${add:-0}) / 1000000000 ))
      if [ "${left_gb}" -lt "${min_free_gb}" ]; then
        echo "refusing to push: ${host} would keep ${left_gb} GB free (< ${min_free_gb} GB)" >&2
        exit 1
      fi
    fi
    rsync -a --delete -e "ssh ${ssh_opts[*]}" "${excludes[@]}" ./ "${host}:${remote_root}/"
    if [ "${native}" = 1 ]; then
      # Isaac Lab + venv: simtoolreal_newton's checkout, same commit, through a symlink.
      remote "cd ${remote_root} && mkdir -p deps && if [ ! -L deps/IsaacLab ]; then \
        if [ -e deps/IsaacLab ]; then echo 'deps/IsaacLab exists and is not a symlink' >&2; exit 1; fi; \
        ln -s ${ur5_isaaclab} deps/IsaacLab; fi; \
        echo \"deps/IsaacLab -> \$(readlink deps/IsaacLab)\"; \
        echo \"mirror \$(du -sh . | cut -f1), free \$(df -h --output=avail ~ | tail -1 | tr -d ' ')\"; \
        [ \$(df -B1G --output=avail ~ | tail -1) -ge 15 ] || echo 'WARNING: less than 15 GB free' >&2"
    fi
    echo "pushed ${repo} -> ${host}:${remote_root}"
    ;;
  stage)
    ckpt="${2:?checkpoint path, relative to bimanual-dg5fs/}"
    cd "${repo}"
    rsync -a --mkpath -e "ssh ${ssh_opts[*]}" "${ckpt}" "${host}:${remote_root}/${ckpt}"
    echo "staged ${ckpt} on ${host}"
    ;;
  status)
    if [ "${native}" = 1 ]; then
      ours="echo 'our supervisors:'; ${native_alive}"
    else
      ours="docker ps -a --filter name=${prefix} --format 'table {{.Names}}\t{{.Status}}\t{{.RunningFor}}'"
    fi
    remote "hostname; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; echo; \
      ( ${ours} ); echo; \
      for f in ${remote_root}/training/logs/queue/*.log; do [ -f \"\$f\" ] || continue; echo \"== \$(basename \$f)\"; \
        grep '^\[sup\]' \"\$f\" | tail -2; grep -a 'Learning iteration' \"\$f\" | tail -1; done"
    ;;
  log)
    # A run name shows the supervisor + trainer log; a container name its launch log.
    name="${2:?container or run name}"
    remote "f=${remote_root}/training/logs/queue/${name}.log; [ -f \$f ] || f=${remote_root}/training/logs/launch/${name}.log; tail -n ${3:-40} \$f"
    ;;
  stop)
    # Stopping kills the supervisor before it can write SUPERVISOR_DONE; write it
    # here so wait_wave.sh does not wait for that run forever.
    name="${2:?container or run name}"
    run="${name#${prefix}[0-9]_}"
    if [ "${native}" = 1 ]; then
      # The run's own process group (supervisor, train.py, sleep), found by its pid
      # file; killed only if one of its members carries the run name.
      remote "cd ${remote_root} && p=\$(cat training/logs/queue/${run}.pid 2>/dev/null); \
        if [ -n \"\$p\" ] && for m in \$(pgrep -g \$p); do tr '\\0' ' ' < /proc/\$m/cmdline; echo; done 2>/dev/null \
             | grep -qE -- '--(run-)?name ${run}( |\$)'; then \
          kill -TERM -- -\$p; for i in \$(seq 30); do pgrep -g \$p > /dev/null || break; sleep 1; done; \
          pkill -KILL -g \$p 2>/dev/null; echo \"stopped ${run} (process group \$p)\"; \
        else echo 'no live supervisor for ${run}'; fi; rm -f training/logs/queue/${run}.pid"
    else
      remote "docker stop ${name} && docker rm ${name}"
    fi
    remote "d=\$(sed 's|^${workspace}|${remote_root}|' ${remote_root}/training/logs/queue/${run}.rundir 2>/dev/null); \
      if [ -n \"\$d\" ] && [ ! -f \"\$d/SUPERVISOR_DONE\" ]; then echo status=stopped > \"\$d/SUPERVISOR_DONE\"; fi"
    ;;
  pull)
    # Light files of every run (or one), plus each run's newest checkpoint, into
    # training/logs/motion_imitation/<HOST>_<run>; the queue logs into training/logs/queue/<host>/.
    cd "${repo}"
    pattern="${2:-*}"
    up="$(tr '[:lower:]' '[:upper:]' <<< "${short}")"
    mkdir -p "training/logs/queue/${short}"
    rsync -a --timeout=180 -e "ssh ${ssh_opts[*]}" "${host}:${remote_root}/training/logs/queue/" "training/logs/queue/${short}/" || true
    for run in $(remote "cd ${remote_root}/training/logs/motion_imitation 2>/dev/null && ls -d ${pattern} 2>/dev/null" || true); do
      newest="$(remote "ls ${remote_root}/training/logs/motion_imitation/${run}/model_*.pt 2>/dev/null | sed -n 's/.*model_\([0-9]*\)\.pt$/\1/p' | sort -n | tail -1")"
      dest="training/logs/motion_imitation/${up}_${run}"
      mkdir -p "${dest}"
      rsync -a --timeout=180 --prune-empty-dirs -e "ssh ${ssh_opts[*]}" \
        --include "config.json" --include "SUPERVISOR_DONE" --include "events.out.tfevents.*" \
        ${newest:+--include "model_${newest}.pt"} --exclude "*" \
        "${host}:${remote_root}/training/logs/motion_imitation/${run}/" "${dest}/"
      echo "pulled ${run} -> ${dest} (newest checkpoint ${newest:-none})"
    done
    ;;
  0|1)
    gpu="$1"; shift
    [ $# -ge 1 ] || { echo "no arguments given" >&2; exit 1; }
    [ "${native}" = 1 ] && [ "${gpu}" != 0 ] && { echo "${host} has GPU 0 only" >&2; exit 1; }
    if [ "$1" = "exec" ]; then
      shift
      name="${prefix}${gpu}_exec_$(date +%Y%m%d_%H%M%S)_$$"
      [ "${SHARE_GPU:-0}" = "1" ] || refuse_busy_gpu "${gpu}"
      if [ "${native}" = 1 ]; then
        native_run "${name}" "training/logs/launch/${name}.pid" "$@"
      else
        docker_run "${name}" "${gpu}" env PYTHONPATH="${workspace}/src:${workspace}/training" "$@"
      fi
      echo "launched ${name} on ${host} GPU ${gpu}: $*"
      echo "  follow: HOST=${host} training/fleet/fleet.sh log ${name}"
      exit 0
    fi
    [ "$1" = "supervise" ] || { echo "use: <gpu> supervise ... or <gpu> exec ..." >&2; exit 1; }
    shift
    run_name="$(sed -n 's/.*--run-name[= ]\([^ ]*\).*/\1/p' <<< "$*")"
    [ -n "${run_name}" ] || { echo "the arguments must carry --run-name" >&2; exit 1; }
    name="${prefix}${gpu}_${run_name}"
    if [ "${native}" = 1 ]; then
      envs="$(sed -n 's/.*--num-envs[= ]\([0-9]*\).*/\1/p' <<< "$*")"
      if [ -z "${envs}" ] || [ "${envs}" -gt 1024 ]; then
        echo "${host}: pass --num-envs <= 1024 (got ${envs:-none})" >&2; exit 1
      fi
    fi
    refuse_busy_gpu "${gpu}"
    if [ "${native}" = 1 ]; then
      native_run "${name}" "training/logs/queue/${run_name}.pid" \
        bash training/fleet/supervise_train.sh --python deps/IsaacLab/.venv/bin/python "$@"
    else
      docker_run "${name}" "${gpu}" bash training/fleet/supervise_train.sh "$@"
    fi
    echo "launched ${name} on ${host} GPU ${gpu}"
    echo "  status: HOST=${host} training/fleet/fleet.sh status"
    ;;
  *)
    sed -n '2,14p' "$0"
    exit 1
    ;;
esac
