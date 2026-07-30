CAD_INTERFACE_PAIR core code repair

Copy every item in this archive directly into:
D:\soyoung\CAD_INTERFACE_PAIR

This patch restores only source code and JSON configuration.
It does not include or modify:
- data\pairs
- data\graphs
- data\manifest
- data\interface_features
- pretrained
- outputs

After copying:
1. python verify.py
2. python train.py --dry_run --batch_size 2
