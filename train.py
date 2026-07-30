# 이 스크립트는 train_full.py의 main 함수를 호출하여 훈련을 시작합니다.
# 훈련에 필요한 기본 설정은 args/train_full.json에서 가져옵니다.
# 사용자는 명령줄에서 추가 설정을 제공할 수 있으며, 이는 JSON 파일의 기본값을 덮어씁니다.   
# 예를 들어, 다음과 같이 명령줄에서 훈련 에포크 수를 20으로 설정할 수 있습니다:
# python train.py --epochs 20   

from __future__ import annotations

import json
import sys
from pathlib import Path

from training.train_full import main


def config_to_cli(config_path: Path) -> list[str]:
    if not config_path.exists():
        return []
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    arguments: list[str] = []
    for key, value in config.items():
        option = f"--{key}"
        if isinstance(value, bool):
            if value:
                arguments.append(option)
        else:
            arguments.extend([option, str(value)])
    return arguments


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    path_config = project_root / "args" / "project_paths.json"
    train_config = project_root / "args" / "train_full.json"
    user_arguments = sys.argv[1:]

    default_arguments = config_to_cli(train_config)
    if "--project_config" not in user_arguments:
        default_arguments.extend(["--project_config", str(path_config)])

    # User arguments are placed last so an explicit CLI value overrides the JSON default.
    sys.argv = [sys.argv[0], *default_arguments, *user_arguments]
    main()
