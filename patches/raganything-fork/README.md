# Modifiche locali a raganything

Salvataggio delle modifiche che esistevano solo nella copia di lavoro sul Dell (F-1251).
Non è codice in uso: niente in questo repository applica queste patch.

- Base a monte: `https://github.com/HKUDS/RAG-Anything.git`, commit `bc960ffc4e84fdd668b33c0b415cec6bdd5f3241`
- `0001`-`0005`: i cinque commit locali, da `git format-patch`; l'ultimo era `2d5299ee2d7189717a3dfa72392b18d50f574d13`
- `uncommitted.patch`: le modifiche mai committate a cinque file; non c'erano file non tracciati

## Ricostruire la copia

`PATCHES` è il percorso assoluto di questa cartella.

```sh
git clone https://github.com/HKUDS/RAG-Anything.git && cd RAG-Anything
git checkout -b fork-dell bc960ffc4e84fdd668b33c0b415cec6bdd5f3241
git am "$PATCHES"/0*.patch
git rev-parse 'HEAD^{tree}'   # atteso: 8a92f4ba5a45cbc09825dd91b147216639d28563
git apply "$PATCHES"/uncommitted.patch
```
