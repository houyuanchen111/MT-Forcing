# Paper figure provenance

These PNG previews are rendered from the existing MT Forcing paper figures. The source PDFs remain in the paper project; only the previews are included in the code repository.

| Preview | Paper source | Rendered size |
| :--- | :--- | :--- |
| `teaser.png` | `SenseTime-Research-Paper-MTForcing/fig/teaser.pdf` | 2400 × 1459 |
| `method.png` | `SenseTime-Research-Paper-MTForcing/fig/method.pdf` | 2400 × 1002 |

Rendered with Poppler on 2026-10-19 at 2400 pixels wide, preserving the complete page and aspect ratio:

```bash
pdftoppm -f 1 -singlefile -scale-to-x 2400 -scale-to-y -1 -png /path/to/fig/teaser.pdf docs/assets/teaser
pdftoppm -f 1 -singlefile -scale-to-x 2400 -scale-to-y -1 -png /path/to/fig/method.pdf docs/assets/method
```

Source PDF SHA-256:

```text
845e89556eb8703c105b581bc226bb726b5fdd1ac9f0331b7fc86deec4fd2ae4  teaser.pdf
e13ba805c6ea6dfefc6dafac35bc7fee84a6c63ca4eadff3b373201773fe2dea  method.pdf
```
