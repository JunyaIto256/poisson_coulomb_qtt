1次元に等間隔で原子が並んでいる場合において，次を考える．
・s軌道のみ(電子分布に重なりがない，または限りなく小さい)
・ガウス型のピークを持つ分布
・原子の数を変化させて比較
・分布や結果などをプロット
この条件で，fftとqttを比較
→ examples/equispaced_atoms_coulomb.jl として実装済み（2026-04-27）

---

## 後日実装候補: Step 5 への ACI 適用（ComplexF64 TT）

現在 src/QTTQFT.jl の Step 5（V̂ = ρ̂ ⊙ K̂）は TCI 再補間のまま。
ACI（AlternatingCrossInterpolation.jl）を ComplexF64 TT に適用できれば O(χ³) 化できる。

現状の問題:
- ACI.elementwise に ComplexF64 の TT を渡したところ 17〜35% の大誤差が発生
- AlternatingCrossInterpolation.jl の ComplexF64 サポートはテストケースが存在しない

実装時の確認事項:
- R=10 程度の小規模テストで ACI の ComplexF64 動作を確認
- ACI の pivot 選択が複素数の絶対値 abs(z) で正しく動作しているか確認
- tolerance=tol*0.1 の設定が ComplexF64 でも有効か検証
- initial_guess に tt_rho_hat（ComplexF64 TT）を渡せるか確認

実装箇所: src/QTTQFT.jl の Step 5（200〜209 行目）