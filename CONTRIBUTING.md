# 기여 가이드

오타, 실행 오류, 더 나은 설명을 환영합니다. 실행 오류는 먼저 [이슈](../../issues/new/choose)의 **실습 오류** 양식으로 알려 주세요.

## 브랜치 전략 (Git Flow)

| 브랜치 | 용도 |
|---|---|
| `main` | 검증된 릴리스. 태그 `vX.Y.Z` 로 배포, 직접 커밋 금지 |
| `develop` | 통합 브랜치. 모든 PR의 대상 |
| `feature/<이슈번호>-<설명>` | 새 슬라이드·실습 추가 |
| `fix/<이슈번호>-<설명>` | 코드·슬라이드 오류 수정 |
| `docs/<이슈번호>-<설명>` | 가이드·위키·워크시트 수정 |
| `original-080421` | 길벗 원본 예제 코드 (수정 금지, 비교용) |

릴리스는 `develop` → `main` PR을 합친 뒤 태그를 붙입니다.

## 커밋 메시지 (깃모지)

`<깃모지> <유형>: <요약>` 형식으로 씁니다. PR 제목도 같습니다.

| 깃모지 | 유형 | 예 |
|---|---|---|
| ✨ | feat | `✨ feat: 7장 DPO 보너스 실습 추가` |
| 🐛 | fix | `🐛 fix: 6장 평가 루프의 배치 수 오류 수정` |
| 📝 | docs | `📝 docs: 3장 가이드에 문제 해결 항목 추가` |
| 🎨 | style | `🎨 style: 슬라이드 코드 글꼴 크기 조정` |
| ♻️ | refactor | `♻️ refactor: 검증 스크립트 구조 정리` |
| ✅ | test | `✅ test: 부록 E 실습 정답 검사 추가` |
| 👷 | ci | `👷 ci: 검증 워크플로에 부록 D 추가` |
| ⬆️ | deps | `⬆️ deps: tiktoken 0.12 로 올림` |
| 🎉 | init | 저장소 시작 |

## 슬라이드를 고칠 때

슬라이드의 원본은 `tools/slides/decks/*.js` 의 덱 명세입니다. `.pptx` 를 직접 고치지 마세요.

```bash
cd tools/slides && npm install          # 최초 1회 (pptxgenjs 패치 자동 적용)
node build.js ch03                       # build/ch03.pptx 강사용 (인자 없으면 전체)
node build.js --student ch03             # build/ch03-student.pptx 학생용 (정답 노트 없음)
cd ../.. && node tools/docs/gen.js       # 가이드·워크시트·정답·위키 다시 생성
node tools/verify/extract.js && python tools/verify/run_slides.py ch03   # 코드 검증
```

빌드한 pptx·pdf 는 저장소에 커밋하지 않습니다(`.gitignore`).

## PR 체크리스트

- [ ] 고친 장의 `run_slides.py` 가 통과한다
- [ ] 덱 명세를 고쳤다면 `gen.js` 로 문서를 다시 생성했다
- [ ] 원본 예제 코드를 고쳤다면 `# [워크북 패치]` 주석과 PATCHES.md 항목을 추가했다
- [ ] 교재 본문을 그대로 옮기지 않았다
