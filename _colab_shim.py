"""Windows에서 google-colab-cli를 쓰기 위한 termios 계열 shim.

colab_cli.console 이 import 단계에서 termios/tty 를 요구하는데 Windows에는 없다.
대화형 console/repl 명령만 그 모듈을 실제로 쓰므로, 더미를 주입하면
new/exec/run/upload/download 같은 비대화형 명령은 그대로 동작한다.
"""
import sys
import types


def install() -> None:
    for name in ("termios", "tty", "fcntl", "pty"):
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)

        def _unavailable(*args, _n=name, **kwargs):
            raise OSError(f"{_n} is not available on Windows")

        for attr in ("tcgetattr", "tcsetattr", "setraw", "setcbreak",
                     "ioctl", "openpty", "fork", "tcflush"):
            setattr(mod, attr, _unavailable)
        mod.TCSADRAIN = 1
        mod.TCSANOW = 0
        mod.TCSAFLUSH = 2
        sys.modules[name] = mod


def run(argv: list[str]) -> int:
    install()
    from colab_cli.cli import main
    saved = sys.argv
    sys.argv = ["colab", *argv]
    try:
        main()
        return 0
    except SystemExit as exc:
        return int(exc.code or 0)
    finally:
        sys.argv = saved


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1:]))
