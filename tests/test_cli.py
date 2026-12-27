from vidislov.cli import build_parser


def test_defaults():
    args = build_parser().parse_args([])
    assert args.model == "small"
    assert args.device is None
    assert not args.list_devices
