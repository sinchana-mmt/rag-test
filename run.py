"""
Run any of the 4 approaches individually for evaluation.

Usage:
    python run.py 1    # Semantic Search only       (port 8101)
    python run.py 2    # OpenAI API                 (port 8102)
    python run.py 3    # Local LLM (Ollama 7B)      (port 8103)
    python run.py 4    # Local SLM (Ollama 1.7B)    (port 8104)
"""

import os
import sys

APPS = {
    "1": ("1_semantic_search", 8101),
    "2": ("2_openai_api", 8102),
    "3": ("3_local_llm", 8103),
    "4": ("4_local_slm", 8104),
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in APPS:
        print(__doc__)
        sys.exit(1)

    choice = sys.argv[1]
    app_dir, port = APPS[choice]

    project_root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_root)
    sys.path.insert(0, project_root)
    sys.path.insert(0, os.path.join(project_root, app_dir))

    import uvicorn
    uvicorn.run(
        f"{app_dir}.main:app",
        host="0.0.0.0",
        port=port,
        reload=True,
        reload_dirs=[os.path.join(project_root, app_dir), os.path.join(project_root, "common")],
    )
