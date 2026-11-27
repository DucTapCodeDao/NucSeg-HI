# Git cho người mới (5 phút)

```bash
git clone https://github.com/<org-or-user>/NucSeg-HE.git
cd NucSeg-HE
git switch -c m3/feat/unetpp          # tạo nhánh mới từ main
# ... sửa code ...
ruff check src scripts tests && pytest
git add src/nucseg/models/unetpp.py tests/test_models.py
git commit -m "feat(models): U-Net++ với deep supervision"
git push -u origin m3/feat/unetpp     # rồi mở Pull Request trên GitHub
```

Cập nhật nhánh khi `main` có thay đổi mới:
```bash
git switch main && git pull
git switch m3/feat/unetpp && git rebase main     # hoặc: git merge main
```

Trên Colab: `!git pull` ở đầu mỗi phiên để có code mới nhất.

Không bao giờ: `git push --force` lên `main`; commit file trong `data/` hay `*.pt`.
