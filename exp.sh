#!/bin/sh

# have job exit if any command returns with non-zero exit status (aka failure)
set -e

sleep 5

mkdir results

# wandb: key comes from the transferred ~/.wandb_api_key (see run_condor.py)
if [ -f .wandb_api_key ]; then
  export WANDB_API_KEY="$(cat .wandb_api_key)"
  rm -f .wandb_api_key
fi
export WANDB_CONFIG_DIR="$PWD/.wandb_config"
export WANDB_CACHE_DIR="$PWD/.wandb_cache"
export WANDB_DATA_DIR="$PWD/.wandb_data"
if ! python -c "import wandb" 2>/dev/null; then
  echo "wandb not in container, installing to ./pylibs"
  # The container's pip is too old to see wandb's prebuilt wheels (it tries to
  # build from source, which needs Go), so use a newer pip from ./pipnew.
  # protobuf and numpy are pinned to the container's versions so the install
  # can't swap out what TensorFlow depends on, and ./pylibs can safely go
  # first on PYTHONPATH.
  python -m pip install --quiet --target "$PWD/pipnew" --upgrade pip \
    && python -m pip freeze 2>/dev/null | grep -iE '^(protobuf|numpy)==' > wandb_constraints.txt \
    && PYTHONPATH="$PWD/pipnew" python -m pip install --quiet --target "$PWD/pylibs" \
         --only-binary wandb --prefer-binary -c wandb_constraints.txt wandb \
    || echo "wandb install failed"
  export PYTHONPATH="$PWD/pylibs${PYTHONPATH:+:$PYTHONPATH}"
  python -c "import wandb; print('wandb', wandb.__version__, 'installed')" \
    || echo "wandb still not importable, training without it"
fi

# launch code
echo "Running main.py"
#xvfb-run -a -s "-screen 0 1024x768x24 -ac +extension GLX +render -noreset" python3 dreamerv3/main.py "$@" --wandb.key "$WANDB_API_KEY"

python -u embodied/agents/director/train.py "$@"

# cp zip_dirs.sh wandb_tests/wandb/
# cd wandb_tests/wandb/
# ./zip_dirs.sh
# mv *.zip ../../