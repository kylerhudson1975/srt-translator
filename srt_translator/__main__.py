import sys


def run():
    argv = sys.argv[1:]
    if argv and argv[0] == "--gui-selftest":
        from .gui import selftest
        return selftest(argv[1:])
    if argv:
        from .cli import main
        return main(argv)
    from .gui import main
    return main()


if __name__ == "__main__":
    sys.exit(run())
