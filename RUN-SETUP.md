0) If machine doesn't have `uv` install it

    ```bash
    wget https://gitcode.com/sxrose/releases/releases/download/uv/uv-x86_64-unknown-linux-gnu.tar.gz

    tar xvf uv-x86_64-unknown-linux-gnu.tar.gz

    export PATH=$PWD/uv-x86_64-unknown-linux-gnu:$PATH
    echo "export PATH=$PWD/uv-x86_64-unknown-linux-gnu:$PATH" >> $HOME/.bashrc
    ```

1) Setup PATHs

    Set `$ASCEND_HOME_PATH` to machine's latest CANN toolchain location
    (e.g. for 63 it's `/data/pri/9.3.0-weekly/cann-9.3.0`
    and `/usr/local/Ascend/cann` on 238)

    CANN ships its own `ptoas` (binary in `$ASCEND_HOME_PATH/bin` and
    Python packages in `$ASCEND_HOME_PATH/python/site-packages`), and
    `set_env.sh` prepends that Python dir to `PYTHONPATH` ahead of the
    venv's site-packages in `sys.path`. Activating the venv fixes `PATH`
    (our `ptoas` binary wins) but not imports: `import ptoas`/`ptodsl`
    then silently loads CANN's copies, mixing versions/ABIs in one process.
    Fix the ordering from the shell side, in this exact order:

    ```bash
    source $ASCEND_HOME_PATH/set_env.sh     # CANN first
    source .venv/bin/activate               # venv second (PATH: ours first)
    SITE=$(python3 -c "import site; print(site.getsitepackages()[0])")
    export PYTHONPATH="$SITE${PYTHONPATH:+:$PYTHONPATH}"   # MUST be after set_env.sh
    ```

2) Create your venv

    ```bash
    uv venv --python 3.12

    source $HOME/.venv/bin/activate
    echo "source $HOME/.venv/bin/activate" >> $HOME/.bashrc
    ```

3) Base packages (mirrors for faster download on overseas run-machines)

    ```bash
    uv pip install pybind11 pyyaml
    uv pip install torch==2.15.0+cpu -f https://mirrors.aliyun.com/pytorch-wheels/cpu
    uv pip install torch-npu==2.15.0 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/
    ```

4) Transfer `ptoas` package via `gitcode` or other means and install

    ```bash
    uv pip install ./ptoas-*.whl
    ```

5) Verify by checking examples at `examples/ptoas-kernels`
