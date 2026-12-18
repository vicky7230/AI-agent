from pathlib import Path
import webbrowser
from utils import TrajectoryViewer


class TrajectoryViewerWrapper:
    def __init__(self, trajectory):
        self.trajectory = trajectory

    def show(self):
        viewer = TrajectoryViewer(self.trajectory)

        page = f"""<!doctype html>
<html>
<head>
    <meta charset="utf-8">
    <title>Agent Trajectory</title>
</head>
<body>
    {viewer._repr_html_()}
</body>
</html>
"""
        output_file = Path(__file__).with_name("trajectory.html")
        output_file.write_text(page, encoding="utf-8")
        webbrowser.open(output_file.as_uri())
        return output_file
