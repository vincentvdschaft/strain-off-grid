# Sourced by every bash shell in the container: use only the GPU with the least memory in use
# (then the lowest load), and hide the others from JAX. Keeps CUDA_VISIBLE_DEVICES if it is set,
# so a script stays on one GPU and `CUDA_VISIBLE_DEVICES=3 solve ...` still works.
if [ -z "${CUDA_VISIBLE_DEVICES+x}" ]; then
    _gpu="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
        | sort -t, -k2,2n -k3,3n | head -1 | cut -d, -f1)"
    [ -z "$_gpu" ] || export CUDA_VISIBLE_DEVICES="$_gpu"
    unset _gpu
fi
