# HƯỚNG DẪN GIT & GITHUB CHO NHÓM NucSeg-HI

Tài liệu gồm hai phần: **(A)** đưa repo lên GitHub lần đầu (M2 làm, ngày N1) và **(B)** quy trình
làm việc hằng ngày với nhánh để 5 người làm song song mà không giẫm chân nhau.
Các lệnh viết cho PowerShell trên Windows; trên macOS/Linux/Colab lệnh `git` giống hệt.

**Mục lục**
1. [Chuẩn bị (mọi người)](#1-chuẩn-bị-mọi-người)
2. [Tạo repo trên GitHub (M2)](#2-tạo-repo-trên-github-m2)
3. [Đẩy repo local lên GitHub (M2)](#3-đẩy-repo-local-lên-github-m2)
4. [Cấu hình repo sau khi đẩy (M2)](#4-cấu-hình-repo-sau-khi-đẩy-m2)
5. [Thành viên tham gia repo](#5-thành-viên-tham-gia-repo)
6. [Mô hình nhánh của nhóm](#6-mô-hình-nhánh-của-nhóm)
7. [Quy trình một việc: từ nhánh tới merge](#7-quy-trình-một-việc-từ-nhánh-tới-merge)
8. [Giữ nhánh cập nhật với main](#8-giữ-nhánh-cập-nhật-với-main)
9. [Giải quyết xung đột (conflict)](#9-giải-quyết-xung-đột-conflict)
10. [Review Pull Request](#10-review-pull-request)
11. [Khi việc của bạn phụ thuộc nhánh người khác](#11-khi-việc-của-bạn-phụ-thuộc-nhánh-người-khác)
12. [Dùng Git trên Google Colab](#12-dùng-git-trên-google-colab)
13. [Những thứ không được commit](#13-những-thứ-không-được-commit)
14. [Sửa sai thường gặp](#14-sửa-sai-thường-gặp)
15. [Gắn tag khi nộp bài](#15-gắn-tag-khi-nộp-bài)
16. [Bảng lệnh nhanh](#16-bảng-lệnh-nhanh)

---

# PHẦN A — ĐƯA REPO LÊN GITHUB

## 1. Chuẩn bị (mọi người)

1. **Tài khoản GitHub**: đăng ký tại https://github.com. Sinh viên nên đăng ký
   **GitHub Education** (https://education.github.com/pack) để có GitHub Pro miễn phí — cần cho
   tính năng bảo vệ nhánh trên repo private (xem 4.3).
2. **Cài Git**: https://git-scm.com/download/win (để mặc định các tùy chọn; bản cài đã kèm
   *Git Credential Manager* để đăng nhập GitHub qua trình duyệt).
3. **Khai báo tên và email** (email nên trùng email tài khoản GitHub để commit hiện đúng người):

   ```powershell
   git config --global user.name "Ho Ten"
   git config --global user.email "email-cua-ban@example.com"
   git config --global init.defaultBranch main
   git config --global pull.rebase false
   ```

4. **Trình soạn thảo khuyến nghị**: VS Code (https://code.visualstudio.com) — có sẵn giao diện Git và
   công cụ giải quyết xung đột. Không thích dòng lệnh: dùng **GitHub Desktop**
   (https://desktop.github.com) — các thao tác bên dưới đều có nút tương ứng.

Kiểm tra: `git --version` in ra phiên bản là được.

## 2. Tạo repo trên GitHub (M2)

1. Đăng nhập GitHub → nút **+** góc trên phải → **New repository**.
2. *Owner*: tài khoản của bạn (hoặc một Organization của nhóm, xem ghi chú).
   *Repository name*: `NucSeg-HI`. *Description*: "Phân đoạn nhân tế bào H&E — đồ án Nhập môn Học sâu".
3. Chọn **Private** (hoặc Public, xem 4.3).
4. **KHÔNG** tick *Add a README*, *Add .gitignore*, *Choose a license* — repo local đã có đủ.
   Tick vào sẽ tạo commit trên GitHub khác với commit local và lần đẩy đầu sẽ bị từ chối.
5. Bấm **Create repository**. Giữ trang đó mở, sẽ dùng URL dạng
   `https://github.com/<ten-tai-khoan>/NucSeg-HI.git`.

> Ghi chú — Organization: có thể tạo một Organization miễn phí (ví dụ `nucseg-team`) làm chủ repo,
> để repo không phụ thuộc tài khoản cá nhân của một người. Không bắt buộc.

## 3. Đẩy repo local lên GitHub (M2)

Repo trên máy đã được `git init` và có commit đầu tiên. Làm lần lượt:

**3.1. Mở terminal trong thư mục repo và xem trạng thái**

```powershell
cd "D:\Tai lieu hoc hanh\Intro to DL\NucSeg-HI"
git status
git log --oneline
```

`git status` liệt kê các file đã sửa nhưng chưa commit (ví dụ `SETUP_STATUS_AND_TODO.txt`,
`CHECKLIST.md`, các file trong `docs/`). Commit chúng trước khi đẩy:

```powershell
git add -A
git status
git commit -m "docs: kế hoạch 4 tuần, checklist, hướng dẫn thành viên và GitHub"
```

Trước khi commit, đọc lại danh sách trong `git status`: **không được có** file trong `data/raw/`,
`data/processed/`, `outputs/`, hay file `.pt`, `.pth`, `.tif`, `.zip`.

**3.2. Thay `DucTapCodeDao` bằng tài khoản thật** (nên làm trước khi đẩy để link trong tài liệu đúng)

Các file có chữ `DucTapCodeDao`: `README.md`, `docs/colab_guide.md`, `docs/HUONG_DAN_THANH_VIEN.md`,
`docs/HUONG_DAN_GITHUB.md`, `notebooks/*.ipynb`. Tìm trong VS Code bằng `Ctrl+Shift+H`
(tìm và thay trong toàn thư mục), rồi commit:

```powershell
git commit -am "docs: điền tên tài khoản GitHub"
```

**3.3. Nối repo local với GitHub và đẩy lên**

```powershell
git remote add origin https://github.com/<ten-tai-khoan>/NucSeg-HI.git
git remote -v
git push -u origin main
```

- Lần đầu, Git Credential Manager mở trình duyệt để đăng nhập GitHub → bấm **Authorize**.
  Thông tin được lưu lại, lần sau không hỏi nữa.
- `-u` gắn nhánh `main` local với `origin/main`; từ lần sau chỉ cần `git push`.
- Tải lại trang GitHub: thấy README, các thư mục `configs/`, `src/`… là thành công.
- Tab **Actions** sẽ chạy CI (ruff + pytest) lần đầu; chờ dấu ✓ xanh (~3–5 phút).

**3.4. Lỗi thường gặp khi đẩy**

| Thông báo | Nguyên nhân | Cách xử lý |
|---|---|---|
| `remote origin already exists` | Đã chạy `remote add` trước đó | `git remote set-url origin <URL>` |
| `rejected ... fetch first` | Repo GitHub đã có commit (lỡ tick README) | `git pull origin main --allow-unrelated-histories`, sửa xung đột nếu có, rồi `git push -u origin main` |
| `Authentication failed` / 403 | Sai tài khoản hoặc không có quyền | Windows: *Credential Manager* → *Windows Credentials* → xóa mục `git:https://github.com`, đẩy lại để đăng nhập lại |
| `src refspec main does not match any` | Chưa có commit nào / nhánh tên khác | `git branch` xem tên nhánh; nếu là `master`: `git branch -M main` |
| `File ... exceeds GitHub's file size limit of 100 MB` | Lỡ commit file lớn | Xem mục 14.4 |

## 4. Cấu hình repo sau khi đẩy (M2)

**4.1. Mời thành viên** — *Settings → Collaborators* (hoặc *Collaborators and teams*) →
**Add people** → nhập username/email của M1, M3, M4, M5. Mỗi người phải bấm **Accept** trong
email mời hoặc tại https://github.com/notifications.

**4.2. Cách merge Pull Request** — *Settings → General → Pull Requests*:
- Tick **Allow squash merging** (mỗi PR thành một commit gọn trên `main`); bỏ tick hai kiểu còn lại.
- Tick **Automatically delete head branches** (tự xóa nhánh trên GitHub sau khi merge).

**4.3. Bảo vệ nhánh `main`** — *Settings → Branches → Add branch protection rule*
(giao diện mới: *Settings → Rules → Rulesets → New branch ruleset*):
- *Branch name pattern*: `main`
- ✅ **Require a pull request before merging** → *Required approvals*: `1`
- ✅ **Require status checks to pass** → tìm và chọn `lint-test` (tên job CI; chỉ hiện sau khi CI đã chạy ít nhất một lần)
- ✅ **Require conversation resolution before merging**
- ✅ Không cho phép *force push* và *deletion*
- (khuyến nghị) **Do not allow bypassing the above settings** để cả chủ repo cũng phải qua PR

> **Lưu ý gói miễn phí:** bảo vệ nhánh trên repo **private** cần GitHub Pro/Team. Ba lựa chọn:
> (1) chủ repo kích hoạt GitHub Pro qua GitHub Education (miễn phí cho sinh viên);
> (2) để repo **Public** (dữ liệu không nằm trong repo nên không vi phạm giấy phép; hỏi giảng viên
> trước nếu môn học yêu cầu giữ kín); (3) giữ private không bảo vệ và **cả nhóm tự tuân thủ**
> quy tắc "không push thẳng vào main".

**4.4. CODEOWNERS** — sửa `.github/CODEOWNERS`: thay `@M1_github`… bằng username thật, bỏ dấu `#`
đầu dòng. Lưu ý theo kế hoạch 4 tuần: `tiling.py` thuộc M3; `metrics/instance.py`, `data/tnbc.py`
thuộc M4. Commit qua một PR (vì `main` đã được bảo vệ).

**4.5. Nhãn và milestone (tùy chọn)** — *Issues → Labels*: tạo `M1`…`M5`, `task`, `bug`, `experiment`.
*Issues → Milestones*: `Tuần 1`…`Tuần 4`. Có thể tạo Issue cho từng mã việc trong `CHECKLIST.md`.

## 5. Thành viên tham gia repo

```powershell
cd "D:\noi-de-code"
git clone https://github.com/<ten-tai-khoan>/NucSeg-HI.git
cd NucSeg-HI
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pre-commit install
pytest -rs
```

`pre-commit install` bật kiểm tra tự động mỗi lần commit (ruff, chặn file > 2 MB, xóa output
notebook). Nếu một hook sửa file, commit sẽ dừng lại: chạy lại `git add` và `git commit` là được.

---

# PHẦN B — LÀM VIỆC VỚI NHÁNH

## 6. Mô hình nhánh của nhóm

```
main  ──●──────────●──────────●──────────●───▶   (luôn chạy được, chỉ nhận PR đã review)
         \        /  \        /  \        /
          ●──●──●     ●──●──●     ●──●──●
        m1/feat/     m3/feat/     m5/exp/
        M1-03-...    M3-01-...    M5-07-...
```

- **`main`**: nhánh duy nhất tồn tại lâu dài. Không ai push thẳng vào `main`.
- **Nhánh làm việc**: tạo từ `main`, mỗi nhánh cho **một mã việc** (hoặc vài việc nhỏ liền nhau),
  sống **1–3 ngày**, merge qua Pull Request rồi xóa.
- **Đặt tên**: `<người>/<loại>/<mã-việc>-<mô-tả-ngắn>`, chữ thường, không dấu, nối bằng gạch ngang.

| Loại | Dùng khi | Ví dụ |
|---|---|---|
| `feat` | thêm chức năng / cài một hàm stub | `m1/feat/M1-03-parse-xml` |
| `fix` | sửa lỗi | `m3/fix/tiling-last-tile` |
| `exp` | config / kết quả thí nghiệm, nhật ký | `m5/exp/M5-08-chon-loss` |
| `docs` | tài liệu, báo cáo, checklist | `m4/docs/M4-13-error-analysis` |
| `test` | chỉ thêm/sửa test | `m2/test/metrics-edge-cases` |
| `refactor` | sắp xếp lại code, không đổi hành vi | `m2/refactor/trainer-logging` |

**Commit message**: `<loại>(<phạm-vi>): <mô tả>`, ví dụ `feat(data): đọc đa giác từ XML MoNuSeg`.
Commit nhỏ, thường xuyên; mỗi commit một ý.

**Ai sửa file nào**: mỗi file trong `src/` có một chủ (dòng `OWNER` đầu file, `CODEOWNERS`).
Cần sửa file của người khác → nhắn họ trước hoặc để họ review PR. File dùng chung dễ xung đột:
`configs/base.yaml`, `CHECKLIST.md`, `docs/experiment_log.md` — sửa ít, merge nhanh.

## 7. Quy trình một việc: từ nhánh tới merge

**Bước 1 — Bắt đầu từ `main` mới nhất**

```powershell
git switch main
git pull
git switch -c m1/feat/M1-03-parse-xml
```

**Bước 2 — Làm việc và commit**

```powershell
git status                      # xem file đã đổi
git diff                        # xem nội dung thay đổi
git add src/nucseg/data/monuseg.py tests/fixtures/monuseg_mini.xml
git commit -m "feat(data): đọc đa giác từ XML MoNuSeg"
```

Nên `git add <file cụ thể>` thay vì `git add -A` để không lỡ đưa file rác vào.

**Bước 3 — Kiểm tra trước khi đẩy**

```powershell
ruff check src scripts tests
pytest -rs
```

Đánh dấu `[x]` cho mã việc trong `CHECKLIST.md` (chỉ dòng của bạn, chỉ sửa ô *Xong*), rồi commit:

```powershell
git add CHECKLIST.md
git commit -m "docs(checklist): xong M1-03"
```

**Bước 4 — Đẩy nhánh lên GitHub**

```powershell
git push -u origin m1/feat/M1-03-parse-xml
```

Lần sau trên cùng nhánh chỉ cần `git push`.

**Bước 5 — Mở Pull Request**
1. Trên GitHub hiện thanh vàng *"… had recent pushes"* → bấm **Compare & pull request**
   (hoặc tab *Pull requests → New pull request*, *base*: `main`, *compare*: nhánh của bạn).
2. Tiêu đề: `[M1-03] Đọc đa giác từ XML MoNuSeg`.
3. Điền template (mục tiêu, cách kiểm tra, ảnh hưởng). Nhắc mã việc đã tick trong checklist.
4. *Reviewers*: tự động theo CODEOWNERS; thêm ít nhất 1 người. Chưa xong hẳn → chọn
   **Create draft pull request** để xin góp ý sớm.

**Bước 6 — Sửa theo review**: sửa code trên **cùng nhánh**, commit, `git push`. PR tự cập nhật.
Bấm *Resolve conversation* cho từng góp ý đã xử lý.

**Bước 7 — Merge**: khi có 1 approval và CI ✓ xanh → **Squash and merge** → **Confirm**.
Nhánh trên GitHub tự xóa (nếu đã bật 4.2).

**Bước 8 — Dọn dẹp máy mình**

```powershell
git switch main
git pull
git branch -d m1/feat/M1-03-parse-xml
git fetch --prune
```

Nếu `git branch -d` báo nhánh "not fully merged" (do squash merge tạo commit mới) mà PR đã merge
thì dùng `git branch -D <tên-nhánh>`.

## 8. Giữ nhánh cập nhật với main

Khi người khác merge vào `main` trong lúc bạn đang làm, đưa thay đổi đó vào nhánh của bạn
**ít nhất mỗi ngày một lần và trước khi mở PR**.

**Cách khuyến nghị — merge (an toàn, không phải force push):**

```powershell
git fetch origin
git merge origin/main
# có xung đột -> xem mục 9
git push
```

**Cách nâng cao — rebase** (lịch sử thẳng hơn, chỉ dùng cho nhánh chỉ mình bạn làm):

```powershell
git fetch origin
git rebase origin/main
# có xung đột: sửa file -> git add <file> -> git rebase --continue   (bỏ cuộc: git rebase --abort)
git push --force-with-lease
```

Không bao giờ rebase hay force push nhánh người khác đang cùng làm, và không bao giờ force push `main`.

## 9. Giải quyết xung đột (conflict)

Xung đột xảy ra khi hai nhánh sửa cùng một chỗ. Git đánh dấu trong file:

```
<<<<<<< HEAD
dòng theo phiên bản của bạn
=======
dòng theo phiên bản trên main
>>>>>>> origin/main
```

1. `git status` → các file ghi *both modified* là file xung đột.
2. Mở file trong VS Code: phía trên mỗi khối có nút **Accept Current / Accept Incoming / Accept Both**
   (hoặc mở *Merge Editor*). Chọn nội dung đúng, hoặc sửa tay cho đúng.
3. Xóa hết các dòng `<<<<<<<`, `=======`, `>>>>>>>`.
4. Chạy lại `pytest` để chắc code vẫn đúng.
5. `git add <file>` rồi `git commit` (khi merge) hoặc `git rebase --continue` (khi rebase).

**Quy tắc riêng cho `CHECKLIST.md`**: giữ **tất cả** dấu `[x]` của cả hai phía — dòng nào là `[x]`
ở bất kỳ phía nào thì giữ `[x]`. Không căn lại cột bảng.

**Quy tắc cho `docs/experiment_log.md`**: giữ cả hai phía (*Accept Both*) — mỗi phía thêm dòng riêng.

**Không chắc chắn?** `git merge --abort` (hoặc `git rebase --abort`) để quay về trạng thái trước,
rồi nhờ chủ file hoặc M2 cùng xử lý.

**Cách giảm xung đột**: nhánh ngắn ngày; merge `main` vào nhánh hằng ngày; không format lại file
của người khác; không đổi thứ tự dòng/khối code khi không cần.

## 10. Review Pull Request

Mỗi PR cần ≥ 1 người review **trong vòng 24 giờ** (thời gian chỉ có 4 tuần).

1. Mở PR → tab **Files changed**. Bấm số dòng để để lại bình luận; *Add single comment* hoặc
   *Start a review* để gom nhiều bình luận.
2. Kiểm tra: đúng docstring/interface chung; có test và test chạy xanh (không còn SKIP cho hàm vừa
   làm); không hard-code đường dẫn/siêu tham số; không có file dữ liệu/checkpoint; CI ✓.
3. Muốn chạy thử: `git fetch origin` rồi `git switch <tên-nhánh-của-PR>`, chạy `pytest`.
4. Bấm **Review changes** → *Approve* (đồng ý) / *Request changes* (cần sửa) / *Comment*.
5. Góp ý cụ thể, lịch sự, đề xuất cách sửa. Việc nhỏ không chặn có thể ghi "nit:" và vẫn Approve.

## 11. Khi việc của bạn phụ thuộc nhánh người khác

Ví dụ: M3 cần `UNetEncoder` của M2 (PR `m2/feat/M2-06-unet` chưa merge).

- **Tốt nhất**: M2 mở PR nhỏ chỉ chứa phần cần thiết và merge sớm (hạn N3). M3 sau đó
  `git fetch origin` + `git merge origin/main` vào nhánh của mình.
- **Nếu gấp**: tạo nhánh từ nhánh của M2:

  ```powershell
  git fetch origin
  git switch -c m3/feat/M3-01-unetpp origin/m2/feat/M2-06-unet
  ```

  Khi PR của M2 đã merge: `git fetch origin` rồi `git merge origin/main`, sau đó mới mở PR của M3
  (base là `main`). Ghi rõ trong PR là phụ thuộc PR của M2.
- Trong lúc chờ, viết code dựa trên interface trong docstring và chạy test với dữ liệu giả.

## 12. Dùng Git trên Google Colab

Khuyến nghị: **viết code trên máy, push lên GitHub; Colab chỉ `pull` và chạy.** Sửa code trực tiếp
trên Colab dễ mất khi phiên bị ngắt.

**Clone repo private bằng token**
1. Tạo token: GitHub → *Settings → Developer settings → Personal access tokens → Tokens (classic)*
   → *Generate new token*: chọn scope `repo`, hạn dùng 30–60 ngày.
   (Token *fine-grained* chỉ dùng được cho repo thuộc chính tài khoản bạn hoặc Organization;
   thành viên được mời vào repo cá nhân của người khác nên dùng token classic.)
2. Colab: biểu tượng **chìa khóa (Secrets)** ở thanh trái → *Add new secret* tên `GH_TOKEN`, dán token,
   bật *Notebook access*. **Không** dán token vào cell hay commit vào repo.
3. Trong notebook:

   ```python
   from google.colab import userdata
   token = userdata.get("GH_TOKEN")
   !git clone https://{token}@github.com/<ten-tai-khoan>/NucSeg-HI.git
   %cd NucSeg-HI
   ```

**Mỗi phiên Colab**: `!git pull` để lấy code mới. Muốn chạy code của nhánh chưa merge:
`!git fetch origin` rồi `!git switch <tên-nhánh>`.

**Bắt buộc phải commit từ Colab** (ví dụ cập nhật nhật ký thí nghiệm):

```python
!git config user.name "Ho Ten"
!git config user.email "email-cua-ban@example.com"
!git switch -c m5/exp/M5-07-buoc1-seed2
!git add docs/experiment_log.md
!git commit -m "exp(step1): seed 2 cả 4 loss"
!git push -u origin m5/exp/M5-07-buoc1-seed2
```

## 13. Những thứ không được commit

| Không commit | Để ở đâu |
|---|---|
| Ảnh, mặt nạ (`data/raw/`, `data/processed/`) | Google Drive nhóm |
| Checkpoint `*.pt`, `*.pth`, log thô (`outputs/`) | Google Drive nhóm (`outputs/` trên Colab là liên kết sang Drive) |
| Token, mật khẩu, file `.env` | Colab Secrets / trình quản lý mật khẩu |
| Output của notebook | tự động xóa bởi `nbstripout` |
| File > 2 MB | bị pre-commit chặn; hình báo cáo nén lại ≤ 1 MB |

Được commit: code, config, `data/splits/*.json`, `results/tables/*`, hình đã chọn trong
`results/figures/`, tài liệu, báo cáo.

## 14. Sửa sai thường gặp

**14.1. Sửa file nhưng muốn bỏ thay đổi (chưa commit)**
```powershell
git restore <file>
```

**14.2. Lỡ `git add` một file**
```powershell
git restore --staged <file>
```

**14.3. Commit sai (chưa push)**
```powershell
git commit --amend -m "message đúng"     # sửa message / thêm file vừa quên vào commit cuối
git reset --soft HEAD~1                  # hủy commit cuối, giữ nguyên thay đổi để commit lại
```

**14.4. Lỡ commit file dữ liệu / file lớn**
- *Chưa push*: `git rm --cached <file>` → `git commit --amend` (nếu nằm ở commit cuối). Kiểm tra
  `.gitignore` đã chặn loại file đó.
- *Đã push*: báo M2 ngay. Không tự sửa lịch sử `main`. Nếu là token/mật khẩu: **thu hồi token ngay**
  trên GitHub rồi tạo token mới — xóa khỏi lịch sử không đủ an toàn.

**14.5. Đã push commit sai lên nhánh làm việc**
```powershell
git revert <mã-commit>      # tạo commit mới đảo ngược commit sai, an toàn khi đã push
git push
```

**14.6. Đang làm dở mà cần chuyển nhánh**
```powershell
git stash                   # cất tạm thay đổi
git switch <nhánh-khác>
# ... làm việc khác ...
git switch <nhánh-cũ>
git stash pop               # lấy lại thay đổi
```

**14.7. Lỡ commit trên `main` local (chưa push)**
```powershell
git switch -c m2/feat/ten-viec      # nhánh mới giữ commit đó
git switch main
git reset --hard origin/main        # đưa main local về giống GitHub
```

**14.8. Không biết mình đang ở đâu**
```powershell
git status
git branch -vv
git log --oneline --graph --all -n 20
```

## 15. Gắn tag khi nộp bài

Ngày N28, sau khi merge PR cuối (M2 làm):

```powershell
git switch main
git pull
git tag -a v1.0-nop-bai -m "Phiên bản nộp đồ án"
git push origin v1.0-nop-bai
```

Trên GitHub: *Releases → Draft a new release* → chọn tag `v1.0-nop-bai`, đính kèm PDF báo cáo và slide.
Link nộp: `https://github.com/<ten-tai-khoan>/NucSeg-HI/tree/v1.0-nop-bai`.

## 16. Bảng lệnh nhanh

| Mục đích | Lệnh |
|---|---|
| Xem trạng thái | `git status` |
| Lấy code mới của main | `git switch main` → `git pull` |
| Tạo nhánh mới | `git switch -c m1/feat/M1-03-parse-xml` |
| Chuyển nhánh | `git switch <tên-nhánh>` |
| Xem thay đổi | `git diff` (chưa add) · `git diff --staged` (đã add) |
| Commit | `git add <file>` → `git commit -m "loại(phạm-vi): mô tả"` |
| Đẩy nhánh lần đầu | `git push -u origin <tên-nhánh>` |
| Đẩy lần sau | `git push` |
| Cập nhật nhánh với main | `git fetch origin` → `git merge origin/main` |
| Hủy merge đang xung đột | `git merge --abort` |
| Liệt kê nhánh | `git branch -a` |
| Xóa nhánh đã merge | `git branch -d <tên-nhánh>` → `git fetch --prune` |
| Lịch sử gọn | `git log --oneline --graph -n 20` |
| Cất tạm thay đổi | `git stash` / `git stash pop` |

**Tài liệu thêm**
- Sách Pro Git (miễn phí): https://git-scm.com/book/en/v2
- GitHub Docs — Pull request: https://docs.github.com/en/pull-requests
- GitHub Docs — Bảo vệ nhánh: https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository
- Luyện tập nhánh trực quan: https://learngitbranching.js.org/?locale=vi
- Quy ước nhóm: [CONTRIBUTING.md](../CONTRIBUTING.md), checklist: [CHECKLIST.md](../CHECKLIST.md)
