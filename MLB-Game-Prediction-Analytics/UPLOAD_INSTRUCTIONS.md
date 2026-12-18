# Upload checklist — existing GitHub repository

This is a full research-focused upgrade to the existing MLB Game Prediction Analytics repository, not a new biomechanics repository. The public link and existing license/history should remain unchanged.

1. Download and extract the ZIP. Sign in to GitHub.
2. Clone your existing repository: `git clone https://github.com/BeijaR327/MLB-Game-Prediction-Analytics.git`.
3. Copy the extracted folder contents (including hidden `.github` and `.gitignore`) into your cloned repository. Overwrite old README, source and requirements files after reviewing. Preserve your existing LICENSE and .git history.
4. If the earlier upgrade had already been uploaded, move its old root-level report files into `reports/legacy/` rather than keeping duplicates.
5. In a terminal from the cloned repository:
   ```bash
   python -m pip install -r requirements.txt
   python -m unittest discover -s tests -v
   python -m src.investigate
   git status
   git add README.md .gitignore UPLOAD_INSTRUCTIONS.md requirements.txt src tests reports notebooks data .github
   git commit -m "Expand MLB prediction into performance research and error analysis"
   git push origin main
   ```
6. Confirm the public README figures render, the included reports open, the GitHub Actions workflow passes, and the linked notebook opens.
7. Suggested description: "MLB pregame win probability research | 20,303 games | Retrosheet + MLB Stats API | feature ablation, calibration, matchup diagnostics and Yankees case study."
8. Review model results and make sure you can explain and reproduce the code, including the limitations. This is AI-assisted development; inspect and adapt it before representing the work in interviews.

The archive has not been pushed to GitHub. The owner should review it before publishing.
