# TinyStrata

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · **Français** · [Español](README.es.md) · [Português](README.pt-BR.md)

**TinyStrata est un moteur d’inférence rapide en cours de développement pour les modèles MoE de la classe 30B, exclusivement sous Windows.** Il vise principalement les PC équipés de cartes graphiques grand public avec **8–24 GB de VRAM** et disposant de **32 GB de mémoire système au maximum**. Il propose une API et une interface de chat optionnelle.

**Les GPU NVIDIA de génération Ampere ou plus récente (CUDA) et les GPU AMD RDNA 4 (HIP/ROCm) sont pris en charge.**

**Limitation de l’affichage AMD :** Avec un GPU intégré AMD et une Radeon distincte pour l’inférence, branchez l’écran sur la Radeon **avant de démarrer Windows**. La sortie vidéo de la carte mère ou du GPU intégré n’est temporairement pas prise en charge : un autre utilisateur a signalé des redémarrages complets du PC, que nous avons reproduits sur notre machine de validation. Déplacer le câble après le démarrage n’a pas empêché une nouvelle panne. La cause reste inconnue ; voir [l’issue nº 10](https://github.com/kbc20f11/TinyStrata/issues/10).

## Pourquoi nous développons TinyStrata

Avec la hausse des prix des composants PC, assembler un PC haut de gamme devient de plus en plus difficile pour beaucoup de personnes.

C’est pourquoi TinyStrata a été créé pour exécuter l’IA localement à grande vitesse sur des PC équipés de cartes graphiques grand public de la classe RTX 3060 ou supérieure. Nous nous concentrons sur l’exécution aussi rapide que possible de modèles MoE relativement petits, de la classe 30B.

Nous visons principalement les PC disposant de **8–24 GB de VRAM et de 32 GB de mémoire système au maximum**. Nous pensons que cette plage correspond aux configurations les plus courantes des PC équipés de cartes graphiques grand public.

Basé sur Strata, TinyStrata cherche à utiliser efficacement la mémoire GPU pour exécuter rapidement des modèles MoE de la classe 30B, même avec une VRAM limitée. Notre objectif est de vous permettre de travailler avec de longues conversations et de longs documents sur votre propre PC.

Le développement se concentre sur l’inférence locale sous Windows et sa mise à disposition par API.

TinyStrata choisit automatiquement les paramètres d’inférence et de mémoire adaptés à votre matériel, pour que vous puissiez commencer à utiliser l’API sans configuration compliquée ni réglages manuels.

## Modèle privilégié

[Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) reste le modèle par défaut, pour son équilibre entre vitesse, consommation de mémoire et qualité des réponses sur les PC équipés de cartes graphiques grand public. TinyStrata se concentre sur les petits modèles MoE et prend également en charge **Gemma 4 26B-A4B-it, LFM2.5-24B-A2B et Clover-35B-A3B-Preview**.

**Qwen3.6-35B-A3B UD-IQ3_XXS** utilise le [GGUF MTP d’Unsloth fixé](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf). Les deux fichiers totalisent environ **15.0 GB** : modèle de langage, poids MTP compris, de **14.1 GB** et projecteur de vision (`mmproj-F16.gguf`) de **0.9 GB**.

**Gemma 4 26B-A4B-it QAT Q4_0** utilise [le modèle et le projecteur de vision officiels de Google](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) avec [l’assistant MTP QAT correspondant d’Unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/7b92b5b28818151e8669af2e45e88d6086f490dd/mtp-gemma-4-26B-A4B-it.gguf). Les trois fichiers totalisent **15.886 GB** : modèle **14.439 GB**, projecteur **1.195 GB** et assistant **0.252 GB**.

**LFM2.5-24B-A2B Q4_K_M** utilise le [GGUF officiel de LiquidAI](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF). Son unique fichier de modèle de langage pèse **14.53 GB**.

**Clover-35B-A3B-Preview IQ3_XXS** utilise par défaut le [GGUF de AtomicChat](https://huggingface.co/AtomicChat/Clover-35B-A3B-Preview-GGUF/blob/4f7e2918e5315634d9d9720ea4f6e8a9a627a875/Clover-35B-A3B-Preview-AD-IQ3_S-IQ3_XXS.gguf), avec **IQ3_XXS pour gate/up et IQ3_S pour down** des experts. Le modèle de langage de **15.515 GB** conserve le tokenizer propre à Clover et ses paramètres GDN bidirectionnels appris. TinyStrata étend la capacité de contexte à **256K**. [Clover officiel indique 128K](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview/blob/main/config.json) ; la qualité générale des réponses au-delà de 128K n’a pas encore été évaluée. Clover officiel est textuel ; TinyStrata ajoute les images en réutilisant le projecteur Qwen3.6 (**0.899 GB**, **16.414 GB** au total). Un projecteur déjà téléchargé pour Qwen est réutilisé. Sélectionnez-le avec `run-api.bat --model-family clover` ; un nouveau profil autonome utilise le port **18083** et conserve ses paramètres dans `config-clover.json`.

Les profils Clover gérés utilisent par défaut le décodage causal sans brouillons D0 (`--clover-mode causal --clover-draft 0`) et MT1 (`STRATA_IQ_MT_MIN=1`). Le réglage KV du profil (`--kv-type clover-auto`) sélectionne FP8 sur les GPU CUDA Ada ou plus récents dotés de 15–25 GiB de VRAM, avec un contexte de 256K et la prise en charge native de FP8. Les autres configurations utilisent INT8. Un réglage KV explicite est prioritaire. L’auto-spéculation exacte D3 reste optionnelle (`--clover-mode self-spec --clover-draft 3 --clover-accept exact`) ; comparez sa vitesse au décodage causal sur votre matériel avant de l’activer. L’encodeur d’images reste sur le GPU par défaut ; `--vision cpu` choisit le CPU et `--vision no` le désactive. Vision prend en charge le causal ou l’auto-spéculation exacte ; diffusion et acceptation par seuil exigent `--vision no`. LowConfidence par blocs et l’acceptation approximative par seuil restent des options expérimentales à activer explicitement ; voir les [options de décodage](benchmark/README.md#english).

Clover propose aussi une recherche optionnelle de répétitions : `--clover-lookup N` propose au plus **0 à 7 tokens**, avec **0/désactivé par défaut**. Les suites déjà présentes dans le prompt ou l’historique sont copiées puis vérifiées par le modèle causal complet avec les mêmes pénalités. Elle exige D0 causal et une température de 0, et accepte les images. Essayez **3** et **7** sur vos tâches ; voir les [mesures et limites de concordance](benchmark/results/clover-lookup-20261107.md). Une correspondance de moins de huit tokens limite les propositions à trois ; en proposer quatre à sept exige au moins huit tokens correspondants.

Les moteurs Qwen, Gemma et LFM utilisent un cache automatique d’experts en VRAM, le calcul d’experts sur CPU depuis la RAM, le streaming des poids à l’entrée et les CUDA Graphs. Ils partagent la même API et permettent de changer de modèle sans redémarrer, avec des paramètres enregistrés séparément pour chaque modèle. Aucun expert sélectionné n’est omis. Ils permettent aussi la croissance automatique de la mémoire KV physique, sans modifier la capacité maximale de contexte.

**La prise en charge de GPT-OSS est arrêtée.** Le modèle ne fait plus partie des cibles actuelles de téléchargement, de lancement ou de benchmark. Les [mesures historiques](benchmark/results/gptoss-adoption-20261110.md) sont conservées ; voir les [conditions de réintroduction](docs/gpt-oss-reintroduction.md).

| Fonction | [Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | [Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it) | [LFM2.5](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) | [Clover](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) |
| --- | --- | --- | --- | --- |
| Contexte maximal | 256K | 256K | 128K | 256K (extension) |
| Entrée d’images | Oui ; encodeur sur GPU par défaut | Oui ; encodeur sur GPU par défaut | Non | Oui (extension TinyStrata ; encodeur résident GPU par défaut) |
| MTP | 3 | 3 | Non | Non (auto-spéculation exacte D3 optionnelle) |
| Formats KV | FP32 / INT8 / FP8 natif | FP16 / INT8 / FP8 natif (expérimental) | FP16 / INT8 / FP8 natif | FP32 / INT8 / FP8 natif |
| KV automatique (par défaut) | FP8 → INT8 | INT8 | FP8 → INT8 | INT8 |

Les images pour Clover sont une extension de TinyStrata, pas une fonction officielle de Clover.

Les en-têtes renvoient aux fiches officielles des modèles. **FP8 → INT8** désigne un KV FP8 et une Attention FP8 native (Tensor Cores sur NVIDIA, WMMA sur AMD RDNA 4) si le GPU et les kernels compilés le permettent, sinon INT8. La précision KV est indépendante de la quantification des poids GGUF ; une précision KV plus faible peut modifier la sortie par rapport à FP32 (Qwen) ou FP16 (Gemma/LFM).

Gemma utilise INT8 par défaut. Le FP8 natif est expérimental et peut être sélectionné explicitement avec `run-api.bat --model-family gemma4 --kv-type fp8-mma`.

La **capacité de contexte automatique** dépend de la VRAM totale du GPU, comme indiqué ci-dessous ; la VRAM libre détermine la taille du cache d’experts. Une valeur explicite de `--max-context N` est prioritaire.

| VRAM totale (exemples) | Qwen3.6 / Gemma 4 / Clover | LFM2.5 |
| --- | ---: | ---: |
| 8 GB | 64K | 64K |
| 12 GB | 128K | 128K |
| 16 GB ou plus | 256K | 128K |

Les classes de capacité tiennent compte des différences signalées par le pilote : une carte de 16 GB indiquant 15.x GiB sélectionne donc toujours 256K pour Qwen, Gemma et Clover.

Si l’exécutable d’un modèle supplémentaire manque, consultez les [instructions de compilation manuelle](README.md#model-focus).

## Installation

Exécutez l’un des deux programmes d’installation dans PowerShell 64 bits :

**Avec interface** ([installation](install-ui.ps1)) : chat à `http://127.0.0.1:3000`, API à `http://127.0.0.1:18080/v1`.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm 'https://raw.githubusercontent.com/kbc20f11/TinyStrata/refs/heads/main/install-ui.ps1' | iex"
```

Utilisez la même commande pour installer et mettre à jour. Ouvrez **TinyStrata → Modèles**, téléchargez un modèle puis sélectionnez-le dans le chat ; l’installation de l’interface ne télécharge aucun modèle automatiquement.

**API seule** ([installation](install.ps1)) : la même API, sans interface.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm 'https://raw.githubusercontent.com/kbc20f11/TinyStrata/refs/heads/main/install.ps1' | iex"
```

Les poids des modèles ne sont pas téléchargés automatiquement. Choisissez un modèle via l’API, ou activez le téléchargement pendant l’installation depuis une copie locale avec `.\install.ps1 -ModelFamily gemma4 -DownloadModel`.

**Runtime AMD par défaut :** les installations et mises à jour automatiques utilisent le **SDK ROCm privé `10.2.0a20260930` (HIP 7.17)** du répertoire de travail, plutôt qu’un ancien `HIP_PATH` global ou SDK système. `-HipDirectory` permet toujours de sélectionner explicitement un SDK personnalisé. Les moteurs des modèles et Vision partagent des fichiers HIP/COMGR/Kpack compatibles et les chemins vérifiés des bibliothèques mathématiques du SDK ; la mise à jour prépare une génération native distincte avant de publier les réglages. Les pilotes, System32 et le PATH système permanent restent inchangés.

Windows HIP utilise la granularité VMM minimale du pilote uniquement après vérification des trois bibliothèques locales, du runtime réellement chargé et de la version HIP compilée correspondante (7.17 ou ultérieure). Les runtimes anciens, incompatibles ou non vérifiés conservent un **minimum de 4 MiB**. Pour revenir aux blocs grossiers, définissez `$env:TINYSTRATA_HIP_VMM_COARSE='1'` avant le démarrage ; **toute valeur non vide les impose**. Supprimez la variable pour rétablir la sélection automatique. Seul **HIP vérifié avec une granularité inférieure à 4 MiB** dispose de **60 secondes** pour terminer normalement le déchargement natif ; les autres chemins gardent leur délai. La restriction d’affichage AMD ci-dessus reste applicable. Voir [la validation et les limites restantes](benchmark/results/hip-runtime-vmm-20261107.md).

L’interface verte optionnelle prend en charge les sept langues du README, les images et les statistiques de génération en direct. Dans **À propos → Paramètres → Apparence**, choisissez **Suivre le système** (par défaut), **Clair** ou **Sombre**. Ce navigateur conserve votre choix après les redémarrages.

L’installateur avec interface pour Windows crée un raccourci **TinyStrata** sur le bureau. Ouvrez-le pour démarrer ou réutiliser l’API et l’interface locales, puis afficher le chat dans le navigateur. L’installateur avec API seule ne crée pas ce raccourci. Vous pouvez aussi exécuter cette commande ou double-cliquer sur `run-ui.bat` :

```powershell
& "$env:LOCALAPPDATA\TinyStrata\run-ui.bat"
```

Pour l’installation avec API seule, utilisez `run-api.bat` :

```powershell
& "$env:LOCALAPPDATA\TinyStrata\run-api.bat" --port 18080
```

### Outils de l’UI et conversations enregistrées

L’onglet **Modèles** permet de télécharger des modèles ou de supprimer leurs fichiers téléchargés. Le sélecteur du chat n’affiche que les modèles installés. Une confirmation est demandée avant suppression. Passez à un autre modèle avant de supprimer le modèle actif. Les fichiers partagés nécessaires à un autre modèle sont conservés.

Les options de réflexion dépendent du modèle : Qwen3.6, Clover et Gemma 4 proposent **Activée / Désactivée**, avec **Activée** par défaut ; LFM2.5 reste toujours **Activée**. Tiel Coder propose **Désactivée / Faible / Moyen / Élevé**, avec **Moyen** par défaut (`xhigh` pour Élevé). L’UI mémorise le choix séparément pour chaque modèle. Les niveaux du [template Sharp](https://huggingface.co/peculiar-ragdoll/Qwen-Sharp-Chat-Templates#setting-reasoning-effort) de Tiel ajoutent des instructions au prompt : ils ne constituent pas un budget numérique de tokens, et Élevé ne garantit pas une meilleure réponse.

Dans une nouvelle UI, la recherche web est **activée par défaut** et utilise **DDGS sans clé API** si aucun fournisseur n’a été enregistré. Décochez **Recherche web**, à côté des **Paramètres de discussion**, pour la désactiver ; ce navigateur conserve ce choix après les redémarrages pour tous les modèles pris en charge. Les choix d’activation, le fournisseur et les clés API déjà enregistrés sont conservés. Le fournisseur, la clé API et le nombre de recherches simultanées se règlent dans ces paramètres. L’exécution Python dans l’environnement isolé est toujours disponible lorsque le modèle en a besoin. Les blocs Python terminés peuvent aussi être exécutés manuellement avec **Exécuter Python**.

- **Recherche :** la recherche et la lecture de pages partagent une limite de 3 consultations web par réponse. Lorsque la recherche web est activée, le modèle peut lire des pages HTTP(S) publiques, sans prise en charge de JavaScript, de l’authentification ou des PDF. La lecture est limitée à 10 secondes ; les réponses de plus de 512 Kio sont rejetées. Le texte renvoyé est limité à 20 000 caractères, avec signalement de toute troncature. Les lectures utilisent un cache de 5 minutes, un intervalle minimal de 2 secondes et la limite de concurrence configurée pour la recherche.
- **Date et heure :** le prompt système initial de l’UI inclut la date locale et le fuseau IANA de l’horloge du PC, fixés pour chaque réponse. Ce contexte de date reste stable au cours d’une même journée locale. La limite des connaissances du modèle n’est pas la date actuelle. `get_current_time` fournit l’heure exacte, éventuellement dans un autre fuseau IANA. L’horloge du PC n’est pas vérifiée sur Internet.
- **Calculatrice :** calcul décimal limité à 100 chiffres significatifs, avec signalement des arrondis, toujours disponible sans lancer Pyodide ni installer de dépendances. Ces outils sont propres à l’UI ; l’inférence par API seule reste inchangée.

### Compaction automatique du contexte

L’option **Compacter automatiquement le contexte** est activée par défaut dans les paramètres de discussion de l’UI. Avant chaque réponse et entre les tours d’outils locaux, l’UI compte le prompt avec le tokenizer du modèle courant. Lorsque le prompt et l’espace réservé à la sortie atteignent **85 %** de la fenêtre de contexte, ce modèle résume les échanges anciens. Au moins les deux derniers messages utilisateur et leurs échanges sont conservés intégralement ; les appels d’outils restent associés à leurs résultats. Les instructions système et les outils disponibles sont préservés.

Le résumé évolutif est enregistré avec la discussion dans SQLite ; l’historique original complet reste visible. Modifier ou remonter dans une partie résumée invalide ce résumé. Un échec ou une interruption ne supprime aucun message. Un résumé peut omettre des détails : il s’agit d’une fonction distincte de la quantification KV. Après compaction, le nouveau préfixe est retraité une fois avant que les tours suivants puissent réutiliser son cache KV.

Cliquez sur **KV** sous le chat pour afficher un diagramme en anneau de l’utilisation du contexte et **Compacter maintenant**. La compaction manuelle fonctionne même si la compaction automatique est désactivée. Les deux derniers échanges utilisateur sont conservés intégralement, et les messages et pièces jointes d’origine restent dans SQLite. Le contexte compacté est chargé immédiatement, sans ajouter de message à la conversation.

À côté, **Répartition des experts** permet de choisir **Auto** ou le **nombre d’experts routés à conserver sur le GPU**. Le pas de réglage est adapté au modèle et le pourcentage est affiché à titre indicatif. L’application du réglage recharge le modèle et enregistre le choix pour ce modèle. La répartition réelle dépend de la VRAM disponible et de la taille des experts. Avec zéro expert, aucun expert routé ne reste en cache GPU ; les poids partagés, le KV et l’encodeur d’images utilisent toujours le GPU.

Sans limite de sortie explicite, jusqu’à **8K tokens**, au maximum un quart du contexte, sont réservés. Le résumé produit jusqu’à **2K tokens**, sans dépasser un huitième du contexte. La taille des images est comptée de manière prudente lorsque leur taille encodée exacte est inconnue. Un message trop volumineux doit encore être raccourci. `POST /v1/chat/token-count` ne génère pas de texte et ne modifie pas le cache KV ; les clients API ne sont pas compactés automatiquement.

Références : [Open WebUI](https://docs.openwebui.com/troubleshooting/context-window/) et [Anthropic](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents).


### Changer de modèle sans redémarrer

`GET /v1/models` liste les modèles pris en charge. Pour télécharger Gemma sur le serveur API en cours et consulter la progression :

```powershell
$api = 'http://127.0.0.1:18080'
Invoke-RestMethod "$api/v1/models"
Invoke-RestMethod "$api/v1/model/download" -Method Post -ContentType 'application/json' -Body '{"model":"gemma-4-26b-a4b-it"}'
Invoke-RestMethod "$api/v1/model/download?model=gemma-4-26b-a4b-it"
```

Répétez la consultation jusqu’à `state: ready`, puis demandez explicitement le changement. Télécharger un modèle inactif le prépare sans l’activer :

```powershell
Invoke-RestMethod "$api/v1/model/switch" -Method Post -ContentType 'application/json' -Body '{"model":"gemma-4-26b-a4b-it"}'
Invoke-RestMethod "$api/v1/model/switch"
```

Pour démarrer directement avec Gemma, exécutez `run-api.bat --model-family gemma4` ; l’API utilise `http://127.0.0.1:18082/v1`. Pour LFM, remplacez `gemma-4-26b-a4b-it` par `lfm2.5-24b-a2b` dans les requêtes de téléchargement, de progression et de changement ci-dessus, ou exécutez `run-api.bat --model-family lfm2` pour le démarrer directement sur `http://127.0.0.1:18081/v1`.

Pour Clover, utilisez `clover-35b-a3b-preview` dans les mêmes requêtes de téléchargement, de progression et de changement. Le port de l’API en cours d’exécution reste inchangé.

Consultez `GET /v1/model/switch` jusqu’à `state: ready`. Pour revenir à Qwen, envoyez la même requête avec `{"model":"qwen3.6-35b-a3b"}`. Le démarrage d’un téléchargement ou d’un changement renvoie `202` ; un changement pendant une génération renvoie `409`, réessayez après sa fin. Les requêtes d’inférence pendant le changement reçoivent `503`. Le port et l’authentification restent inchangés. La sélection vaut pour la session actuelle du serveur ; au redémarrage, le modèle choisi dans le lanceur est utilisé.

## Vitesse mesurée — Qwen3.6

**Dernière mesure par capacité (2026-11-12) :** [Les cinq modèles avec 24/16/12/8 Go](benchmark/results/rtx-pro-4000-blackwell-sff-20261112.md), avec les voies KV par défaut actuelles, une réservation réelle de VRAM et un démarrage par condition. Les mesures couvrent la génération, les entrées 4K/16K et les images. Cette mesure unique reste distincte des comparaisons KV répétées historiques ci-dessous.

Mesuré le **2026-11-03** sous Windows avec une RTX PRO 4000 Blackwell SFF Edition (24 GB), un Ryzen 9 7945HX3D, 64 GB de RAM et le modèle Unsloth MTP UD-IQ3_XXS fixé pour ce projet. L’encodeur d’images est resté sur GPU pendant les requêtes par API. Le raisonnement, les valeurs d’échantillonnage par défaut du modèle à cette date (température 0.7) et MTP 3 étaient activés. Les blocs d’entrée et la répartition des experts étaient automatiques ; la capacité de contexte était fixée selon la classe de VRAM. Le chemin hybride CUDA Graph est resté désactivé par défaut et les CUDA Graphs habituels en exécution entièrement sur GPU sont restés actifs.

| Mémoire disponible | Capacité de contexte | Génération INT8 | Génération FP8 native | Remarques |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 256K | 141.52 tok/s | 134.41 tok/s | Tous les poids résidents en VRAM |
| environ 16 GB | 256K | 103.69 tok/s | 105.15 tok/s | 8 GiB occupés séparément ; experts calculés sur CPU et GPU |
| environ 12 GB | 128K | 92.89 tok/s | 94.74 tok/s | 12 GiB occupés séparément ; experts calculés sur CPU et GPU |
| environ 8 GB | 64K | 67.17 tok/s | 69.95 tok/s | Calcul des experts sur GPU et CPU |

Les mêmes trois textes ont été exécutés deux fois par configuration FP8/INT8 avec les valeurs d’échantillonnage par défaut du modèle et 128 tokens générés par requête, raisonnement compris. La vitesse est le nombre total de tokens divisé par le temps total de décodage, hors chargement et traitement de l’entrée ; le contexte indique la capacité du cache. Les lignes avec moins de mémoire réservent 8, 12 ou 16 GiB sur le même GPU de 24 GB et utilisent le contexte de cette classe de VRAM ; ce ne sont pas des mesures de GPU physiques de 16/12/8 GB.

INT8 et FP8 ont été mesurés en alternance avec quatre démarrages indépendants par format, chacun exécutant les trois entrées deux fois avec 128 tokens générés par requête ; voir la [comparaison directe](benchmark/results/qwen-kv-direct-20261103.md) pour les détails.

Les [comparaisons CPU, GPU Clover et checkpoints inspirées de Basalt](benchmark/results/basalt-adoption-20261105.md#english) utilisent des réglages contrôlés distincts et ne remplacent pas les tableaux de mesures historiques.

Les [mesures de fusion GDN de Clover](benchmark/results/gdn-chain-20261105.md#english) comparent plusieurs exécutions entièrement sur GPU et un mode hybride à budget Expert fixe ; Qwen conserve son chemin par défaut.

[La fusion des résultats CPU en mode hybride et le réglage du nombre de threads à partir de mesures](benchmark/results/basalt-remaining-20261105.md#english)
sont documentés séparément ; les tableaux historiques restent inchangés.

[Le choix des tampons temporaires selon la VRAM disponible](benchmark/results/portable-hybrid-20261105.md#english)
est décrit dans des mesures contrôlées distinctes.

## Vitesse mesurée — Gemma 4

Mesuré sur le même PC Windows avec 64 GB de RAM, Gemma 4 26B-A4B-it QAT Q4_0 et son assistant MTP QAT correspondant. L’encodeur d’images est resté sur GPU pendant les requêtes par API. MTP 3, les CUDA Graphs et les valeurs de raisonnement et d’échantillonnage propres au modèle étaient activés ; la capacité de contexte était fixée selon la classe de VRAM, tandis que les blocs d’entrée et la répartition des experts étaient automatiques.

Le FP8 natif et INT8 ont été mesurés le **2026-10-27**.

| VRAM disponible | Capacité de contexte | INT8 (par défaut) | FP8 natif (expérimental) | Remarques |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 256K | 115.89 tok/s | 115.46 tok/s | INT8 / FP8: Calcul des experts sur GPU |
| Environ 16 GB | 256K | 102.83 tok/s | 100.86 tok/s | INT8 / FP8: Calcul des experts sur GPU et CPU |
| Environ 12 GB | 128K | 85.53 tok/s | 91.71 tok/s | INT8 / FP8: Calcul des experts sur GPU et CPU |
| Environ 8 GB | 64K | 52.98 tok/s | 55.09 tok/s | INT8 / FP8: Calcul des experts sur GPU et CPU |

Les mêmes trois textes ont été exécutés deux fois par configuration FP8/INT8 avec les valeurs d’échantillonnage par défaut du modèle et 128 tokens générés par requête, raisonnement compris. La vitesse est le nombre total de tokens divisé par le temps total de décodage, hors chargement et traitement de l’entrée ; le contexte indique la capacité du cache. Les lignes avec moins de mémoire réservent 8, 12 ou 16 GiB sur le même GPU de 24 GB et utilisent le contexte de cette classe de VRAM ; ce ne sont pas des mesures de GPU physiques de 16/12/8 GB.

## Vitesse mesurée — LFM2.5

Mesuré sur le même PC Windows avec 64 GB de RAM et le LFM2.5-24B-A2B Q4_K_M officiel, sans MTP ni Vision. Les CUDA Graphs et les valeurs de raisonnement et d’échantillonnage propres au modèle étaient activés ; la capacité de contexte était fixée selon la classe de VRAM, tandis que les blocs d’entrée et la répartition des experts étaient automatiques.

Le FP8 natif et INT8 ont été mesurés le **2026-10-27**.

| VRAM disponible | Capacité de contexte | INT8 | FP8 natif (par défaut) | Remarques |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 128K | 143.85 tok/s | 148.61 tok/s | INT8 / FP8: Calcul des experts sur GPU |
| Environ 16 GB | 128K | 138.14 tok/s | 139.22 tok/s | INT8 / FP8: Calcul des experts sur GPU et CPU |
| Environ 12 GB | 128K | 115.61 tok/s | 117.90 tok/s | INT8 / FP8: Calcul des experts sur GPU et CPU |
| Environ 8 GB | 64K | 79.74 tok/s | 81.39 tok/s | INT8 / FP8: Calcul des experts sur GPU et CPU |

Les mêmes trois textes ont été exécutés deux fois par configuration FP8/INT8 avec les valeurs d’échantillonnage par défaut du modèle et 128 tokens générés par requête, raisonnement compris. La vitesse est le nombre total de tokens divisé par le temps total de décodage, hors chargement et traitement de l’entrée ; le contexte indique la capacité du cache. Les lignes avec moins de mémoire réservent 8, 12 ou 16 GiB sur le même GPU de 24 GB et utilisent le contexte de cette classe de VRAM ; ce ne sont pas des mesures de GPU physiques de 16/12/8 GB.

## Vitesse mesurée — Clover

Mesuré le **2026-11-02** sous Windows avec une RTX PRO 4000 Blackwell SFF Edition (24 GB), un Ryzen 9 7945HX3D et 64 GB de RAM, avec Clover Preview IQ3_XXS. Le mode causal D0, le raisonnement et l’encodeur d’images résident sur GPU étaient activés. Les workers CPU, blocs d’entrée et placements des experts étaient automatiques ; l’environnement définissait `STRATA_IQ_MT_MIN=1` et `STRATA_EXP_MODE=8`.

| VRAM disponible | Capacité de contexte | Génération INT8 | Génération FP8 native | Remarques |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 256K | 91.61 tok/s | 94.67 tok/s | Experts GiB — INT8 : 12.34 → 12.34 ; FP8 : 12.34 → 12.34 |
| Environ 16 GB | 256K | 58.16 tok/s | 58.17 tok/s | Experts GiB — INT8 : 6.55–6.60 → 6.07–6.22 ; FP8 : 6.55–6.60 → 6.11–6.19 |
| Environ 12 GB | 128K | 51.31 tok/s | 50.89 tok/s | Experts GiB — INT8 : 3.08–3.18 → 2.80–3.04 ; FP8 : 2.94–3.18 → 2.80–3.04 |
| Environ 8 GB | 64K | Instable (3/4 démarrages) | 39.75 tok/s | Experts GiB — INT8 : 0.00 → 0.00 (3/4) ; FP8 : 0.00 → 0.00; INT8/FP8: experts de décodage sur CPU ; calcul dense/entrée en streaming sur GPU |

Quatre démarrages indépendants ont été tentés pour chaque configuration KV/VRAM avec les entrées, l’échantillonnage et le chronométrage de v1. Les valeurs numériques nécessitent quatre démarrages réussis ; les échecs et résultats mixtes sont indiqués. Cette variante contrôlée est distincte du profil v1 standard et du réglage causal D0/INT8 utilisé par défaut dans les profils gérés à l’époque. Le cache d’experts indique les allocations réelles des démarrages réussis : démarrage → après l’entrée 16K. [Résultats complets et conditions](benchmark/results/rtx-pro-4000-blackwell-sff.md).

Les lignes à mémoire réduite réservent et écrivent 8, 12 ou 16 GiB sur la même GPU de 24 GB, avec des capacités de contexte de 256K / 256K / 128K / 64K. Ce ne sont pas des mesures de GPU physiques de 16/12/8 GB. Le choix automatique des blocs distingue ces résultats du réglage local précédent à bloc fixe de 2 048 tokens.

## Vitesse mesurée — AMD Radeon (HIP)

Vitesse sur cartes Radeon, mesurée avec [tinystrata-bench-v1](benchmark/README.md#english). Chaque carte a sa propre page avec le matériel, le pilote, le commit du moteur, les réglages et toutes les colonnes : [`benchmark/results/`](benchmark/results/). Valeurs : génération / entrée 4K / entrée 16K, en tok/s. Les valeurs Clover utilisent la variante exact D3.

**Paramètres enregistrés actuels :** [RX 9060 XT, 2026-11-09 (cinq modèles, un passage)](benchmark/results/rx-9060-xt.md#current-saved-settings--2026-11-09-one-pass). Le tableau ci-dessous conserve la comparaison historique à profil v1 fixe.

| GPU | Qwen3.6 UD-IQ3_XXS | Gemma 4 QAT Q4_0 | LFM2.5 Q4_K_M | Clover IQ3_XXS (exact D3, Vision GPU) |
| --- | ---: | ---: | ---: | ---: |
| [RX 9060 XT](benchmark/results/rx-9060-xt.md) | 82.95 / 895.98 / 808.59 | 78.07 / 2482.20 / 2338.68 | 93.14 / 2062.80 / 1694.56 | 41.67 / 942.27 / 892.94 |
| [RX 9070 XT](benchmark/results/rx-9070-xt.md) | 89.11 / 1056.20 / 1383.33 | 87.81 / 2977.93 / 3667.40 | 102.67 / 2601.75 / 2531.47 | 39.86 / 888.74 / 1215.40 |

Cette mesure Clover utilise exact D3/INT8/MT1 avec l’encodeur d’images résident sur GPU ; D3 n’est plus le défaut de l’application. Première sortie / fin avec image : **2.43 / 4.54 s** (RX 9060 XT), **2.61 / 5.47 s** (RX 9070 XT) ; cache d’experts : **7.32–8.10 → 7.18–7.95 GiB** (RX 9060 XT), **6.84 → 6.70 GiB** (RX 9070 XT) (démarrage → après l’entrée 16K). [Conditions et vérifications d’images](benchmark/results/rx-9060-xt.md#clover-vision-with-exact-d3-2026-11-01).

**Clover IQ3_XXS — RX 9060 XT (2026-11-01 ; historique avant le partage d’attention)**

Les mêmes entrées fixes ont été mesurées avec un contexte de 128K, une allocation KV physique progressive, le raisonnement activé, les workers CPU/blocs automatiques et quatre démarrages API indépendants par profil. Les lignes exact historiques étaient des variantes distinctes ; le causal INT8 reste le contrôle v1 fixe avec ses réglages d’origine sans Vision. Cache d’experts : démarrage → après 16K, en GiB.

| Profil | KV | Génération, entrée courte tok/s | Entrée 4K tok/s | Génération après 4K tok/s | Entrée 16K tok/s | Génération après 16K tok/s | Cache d’experts GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Causal, standard (référence) | INT8 | 41.27 | 962.29 | 38.05 | 877.43 | 35.68 | 9.98 → 9.83 |
| Causal, MT1 (référence) | INT8 | 40.64 | 962.21 | 36.99 | 877.58 | 35.77 | 9.98 → 9.83 |
| Auto-spéculation exacte D3 (optionnelle) | INT8 | 49.39 | 963.95 | 33.06 | 878.30 | 33.83 | 9.98 → 9.83 |
| Auto-spéculation exacte D3 | FP8 (optionnel) | 46.11 | 959.49 | 28.94 | 872.02 | 18.00 | 9.98 → 9.83 |

Il s’agit de mesures de contrôle historiques, avant le partage d’attention. Sous HIP, Clover utilise le causal D0, KV INT8 et MT1 par défaut ; exact D3 est optionnel. Ces anciens résultats D3 ne mesurent pas le défaut actuel. La diffusion par blocs et l’acceptation par seuil restent expérimentales. [Paramètres et contrôles de qualité](benchmark/results/rx-9060-xt.md#clover-hip-int8-query-sharing-2026-11-01) / [Ancienne comparaison IQ3](benchmark/results/rx-9060-xt.md#clover-iq3-2026-10-31) / [Anciennes mesures Q4_0](benchmark/results/rx-9060-xt.md#clover-causal-and-native-block-diffusion-2026-10-31).

**Clover HIP INT8 : requêtes d’attention partagées — RX 9060 XT (2026-11-01 ; avant Vision, historique)**

KV INT8 ; quatre démarrages API indépendants par profil, en ordre intercalé. La génération courte est limitée à 128 tokens de sortie, les essais 4K/16K/64K à 32. Le contrôle de l’ancien défaut causal utilise l’arithmétique CPU habituelle (MT2) ; les deux lignes D3 utilisent MT1. Ces mesures précèdent Vision ; l’encodeur d’images n’était pas résident. Les lignes D3 utilisent D3/INT8/MT1, qui reste un profil optionnel. [Conditions, qualité et résultats](benchmark/results/rx-9060-xt.md#clover-hip-int8-query-sharing-2026-11-01).

| Profil | Génération courte tok/s | Génération après 4K tok/s | Génération après 16K tok/s | Génération après 64K tok/s | Entrée 64K tok/s | Cache d’experts GiB : démarrage → 64K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Causal MT2 (ancien défaut/contrôle) | 41.16 | 38.04 | 36.40 | 24.11 | 662.52 | 9.98 → 9.35 |
| Exact D3 MT1 (sans partage d’attention/contrôle) | 49.78 | 33.35 | 34.11 | 17.51 | 663.12 | 9.98 → 9.35 |
| Exact D3 MT1 (avant Vision) | 49.49 | 34.87 | 39.30 | 26.62 | 664.65 | 9.98 → 9.35 |

## Quel projet choisir ?

| Votre objectif et votre matériel | Projet |
| --- | --- |
| Vous souhaitez une inférence Qwen3.6 / Gemma 4 / LFM2.5 / Clover sous **Windows**, avec **8–24 GB de VRAM et 32 GB de mémoire système au maximum**, par exemple sur un PC équipé d’une carte graphique grand public. | TinyStrata (**Windows uniquement**, en développement) |
| Vous disposez à la fois **d’un GPU de la classe RTX 3060 ou supérieure** et **de 64 GB de mémoire système ou plus**. | Nous recommandons [Strata (projet amont)](https://github.com/Niko1221/Strata). |
| Vous souhaitez une **interface de chat avec statistiques en direct**. | TinyStrata avec l’[installation UI optionnelle](install-ui.ps1). |

## Répartition de la mémoire — Qwen3.6

Un modèle MoE contient de nombreux **experts** : des réseaux neuronaux plus petits sélectionnés pour chaque token. TinyStrata conserve autant d’experts que possible dans la mémoire GPU (VRAM). Pendant la génération, il peut calculer les experts sélectionnés qui ne sont pas en cache sur le CPU, en utilisant la mémoire système. Lors du traitement de lots d’entrée plus volumineux, il peut à la place transférer les poids des experts depuis la RAM via des tampons GPU temporaires. Les experts sélectionnés par le modèle restent inclus dans le calcul.

Les fichiers du modèle téléchargés représentent environ **15.0 GB** au total : **14.1 GB** pour le modèle de langage (poids MTP compris) et **0.9 GB** pour le projecteur de vision (`mmproj-F16.gguf`). Le modèle de langage n’a pas besoin de tenir entièrement dans la VRAM. La mémoire GPU doit également accueillir l’encodeur de vision et les tampons de traitement d’image, le **cache KV** de la conversation, les autres poids du modèle et les tampons de calcul temporaires :

![Répartition de la mémoire entre la VRAM du GPU et la mémoire système dans TinyStrata](assets/memory-sharing.png)

Il s’agit d’un schéma de répartition avec le traitement d’image par défaut sur GPU, pas d’un partitionnement de taille fixe. À chaque chargement du modèle, TinyStrata démarre et préchauffe l’encodeur de vision sur le GPU avant de charger le modèle de langage ; ses poids et ses tampons de travail préchauffés restent résidents. Il alloue ensuite les premières pages KV, les autres poids et les tampons de travail, puis dimensionne le cache d’experts selon la VRAM libre restante. Sous Windows, il utilise la plus petite valeur entre la mémoire libre indiquée par CUDA et la VRAM dédiée libre indiquée par le pilote NVIDIA, lorsque les deux sont disponibles.

Le contenu du cache change selon les experts utilisés. Avec la croissance KV par défaut, les conversations courtes laissent davantage de VRAM aux experts ; lorsque la séquence grandit, le cache d’experts rend de la mémoire à KV. Les nouvelles requêtes plus courtes peuvent rendre les pages KV inutilisées au cache d’experts. `run-api.bat --kv-whole` alloue toute la capacité KV dès le départ ; `run-api.bat --kv-grow` rétablit la croissance. Les autres applications peuvent toujours consommer de la VRAM.

Le placement des experts vise normalement une marge de 768 MiB. Dans le mode `--kv-whole` de Qwen, comme dans Strata, lorsque tous les experts du modèle principal sont près de tenir en VRAM, il peut libérer les copies compactées des poids Q8, réduire un tampon de scores Attention s’il existe et ramener la marge à 256 MiB ; les experts MTP peuvent fonctionner sur le CPU. `--vram-reserve-mib N` fixe explicitement la réserve. Il s’agit d’un objectif au moment du placement, pas d’une garantie permanente de mémoire libre.

Davantage d’experts résidents sur le GPU signifie généralement moins de travail pour le CPU. En mode hybride, la mémoire système conserve également des copies des experts mis en cache dans la VRAM ; ajouter de la VRAM ne réduit donc pas l’utilisation de la RAM octet pour octet. Laissez aussi de la RAM au système d’exploitation et aux autres applications. Une plus grande **capacité de RAM** permet de conserver les données du modèle, mais la vitesse dépend également du CPU, de la bande passante de la RAM et du GPU. La « mémoire GPU partagée » de Windows diffère du calcul délibéré des experts sur le CPU par TinyStrata.

Le cache KV reste dans la VRAM ; la mémoire système contient les données des experts pour ce mécanisme de déport. Une longue conversation a donc toujours besoin de suffisamment de mémoire GPU pour son cache KV.

## Paramètres automatiques — Qwen3.6

Les nouvelles configurations choisissent automatiquement KV/Attention et la capacité de contexte. Vous n’avez pas besoin de sélectionner un profil pour 8 GB, 12 GB ou 16 GB.

Pour Qwen3.6 et LFM2.5, une RTX 3060 sélectionne INT8. Les environnements RTX 40/50 et AMD RDNA 4 pris en charge sélectionnent automatiquement le FP8 natif ; le moteur vérifie les noyaux compilés et les capacités du GPU ainsi que la génération matérielle. Si le FP8 natif n’est pas disponible, le mode automatique utilise INT8. Gemma utilise INT8 par défaut sur NVIDIA comme sur AMD. Cela sélectionne un chemin pris en charge sans exécuter de benchmark de vitesse ou de qualité au démarrage.

Le moteur natif estime la taille des blocs d’entrée au démarrage, en choisissant 512, 1024, 2048 ou 4096 tokens selon la VRAM libre, la capacité de contexte et la possibilité de placer les experts sur le GPU. Des blocs plus grands peuvent réduire les transferts répétés de poids de la RAM vers le GPU pendant le traitement des entrées. `run-api.bat --chunk N` fixe la taille ; `run-api.bat --chunk auto` rétablit la sélection automatique native.

La capacité de contexte est la limite logique de l’entrée et de la sortie générée réunies. Par défaut, la mémoire KV physique est allouée à mesure que la conversation grandit, au lieu de réserver toute la capacité pour une conversation courte. Les documents longs nécessitent toujours davantage de calcul et, à terme, davantage de mémoire KV.

À pleine capacité, le cache KV INT8 de Qwen occupe environ **0.71 GiB à 64K, 1.42 GiB à 128K et 2.84 GiB à 256K**, couche MTP comprise ; les autres poids et tampons de travail s’y ajoutent. Dans cette implémentation, le FP8 natif utilise approximativement le même espace de stockage KV que l’INT8 ; son intérêt réside dans un chemin de calcul différent, plutôt que dans un cache nettement plus petit.

La capacité de contexte est choisie selon la VRAM totale du GPU ; le cache d’experts est ensuite ajusté à la VRAM libre restante au chargement. Les autres applications qui utilisent de la VRAM laissent moins de place aux experts en cache sur GPU. L’API rejette les entrées qui dépassent la capacité de contexte au lieu de les tronquer silencieusement.

La quantification des poids GGUF et la précision KV sont distinctes. Le modèle UD-IQ3_XXS sélectionné possède des poids compressés ; INT8 ou FP8 décrit le cache de conversation et son chemin Attention. Une précision KV plus faible peut modifier les réponses ; ces modes ne promettent donc pas une sortie identique à celle du cache KV FP32. L’implémentation conserve toutes les positions de contexte visibles et chaque expert sélectionné par le modèle.

Les nouvelles configurations du lanceur utilisent MTP 3, qui propose plusieurs tokens à l’avance et les vérifie avec le modèle principal. Cela peut accélérer la génération, mais le gain dépend du nombre de propositions acceptées. La vérification vise à préserver le comportement de décodage du modèle principal ; des différences dans les chemins d’exécution numérique peuvent néanmoins modifier les tokens. Activer MTP ne garantit donc pas une sortie identique à celle obtenue en le désactivant.

MTP prend en charge la génération gloutonne et l’échantillonnage fondé sur la température, y compris les pénalités de répétition, de fréquence et de présence. Pour les requêtes avec échantillonnage, le modèle principal échantillonne chaque ligne de vérification, et seul le préfixe concordant de la proposition est accepté.

Qwen et Gemma proposent aussi `--lookup-draft N` en option (**0–7**, nombre maximal de tokens proposés) et `--mtp-auto 0|1` à titre expérimental ; **les deux valent 0/désactivé par défaut**. Lookup copie les suites connues du prompt ou de l’historique et vérifie chaque token avec l’échantillonneur et les pénalités existants du modèle principal, y compris aux températures habituelles. Tous les experts sélectionnés sont calculés, sans acceptation approximative ni omission de fin. Les valeurs par défaut sont **MTP 3** et les températures **Qwen 1.0 / Gemma 1.0**. Le MTP automatique n’accélère pas toutes les tâches et reste désactivé. Voir les [mesures de développement contrôlées et leurs limites](benchmark/results/qwen-gemma-speculation-20261107.md), distinctes du benchmark v1 fixe.

Les paramètres explicites remplacent les choix automatiques, et les paramètres déjà sélectionnés manuellement restent en vigueur. Par exemple, `run-api.bat --kv-type int8` impose INT8 ; `run-api.bat --kv-type auto --max-context auto --expert-vram auto` rétablit la sélection automatique de KV, du contexte et du placement des experts.

## Serveur API

TinyStrata fournit des API Chat Completions (`/v1/chat/completions`) et Responses (`/v1/responses`) compatibles avec OpenAI ainsi qu’une API Messages (`/v1/messages`) compatible avec Anthropic, avec génération en streaming. Utilisez l’interface TinyStrata optionnelle, un client API ou une interface externe.

Les nouvelles configurations utilisent des paramètres d’échantillonnage propres à chaque modèle. Les valeurs de chaque requête sont prioritaires ; les réglages personnalisés enregistrés restent inchangés.

Qwen3.6 suit les [recommandations officielles pour les tâches générales en mode raisonnement](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#best-practices). Les anciens tableaux de benchmarks conservent la température 0.7 utilisée lors des mesures ; le protocole v1 fixe reste inchangé.

| Paramètre | Qwen3.6 | Gemma 4 | LFM2.5 | Clover |
| --- | ---: | ---: | ---: | ---: |
| `temperature` | 1.0 | 1.0 | 0.1 | 0.0 |
| `top_p` | 0.95 | 0.95 | 1.0 | 1.0 |
| `top_k` | 20 | 64 | 50 | 64 |
| `min_p` | 0.0 | 0.0 | 0.0 | 0.0 |
| `presence_penalty` | 1.5 | 0.0 | 0.0 | 0.9 |
| `frequency_penalty` | 0.0 | 0.0 | 0.0 | 0.0 |
| `repetition_penalty` | 1.0 | 1.0 | 1.05 | 1.05 |
| `enable_thinking` | true | true | true (toujours activé) | true (désactivable) |
| `max_tokens` (raisonnement compris) | 32768 | 32768 | 32768 | 24576 |

L’API écoute par défaut sur `http://127.0.0.1:18080`. Pour utiliser un autre port, exécutez `run-api.bat --port 18081` depuis le dossier d’installation de TinyStrata.

Pour Qwen et Clover, `run-api.bat --vision gpu` traite les images sur GPU (valeur par défaut des nouvelles configurations) ; `--vision cpu` utilise le CPU et `--vision no` désactive les images. `--vision-tokens N` fixe le nombre maximal de tokens d’image (4096 par défaut). Ces choix sont enregistrés et conservés lors des prochains démarrages si ces options sont omises.

L’API peut démarrer avant l’installation des fichiers du modèle. Lorsque Qwen est sélectionné, `POST /v1/model/download` avec un corps JSON vide (`{}`) télécharge le [modèle de langage Unsloth Qwen3.6-35B-A3B MTP UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf) fixé pour ce projet (14.1 GB, poids MTP compris) et son [projecteur de vision](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/mmproj-F16.gguf) (0.9 GB), soit environ **15.0 GB au total**. Il vérifie les sommes de contrôle SHA-256 des deux fichiers, extrait le tokenizer et les charge. `GET /v1/model/download` indique la progression ; les téléchargements interrompus peuvent reprendre. Une nouvelle requête de téléchargement réutilise la tâche active, et `POST /v1/model/download/cancel` peut annuler le transfert ou la vérification. La fin du téléchargement ne signifie pas que l’inférence est prête : attendez que l’état du téléchargement passe à `ready` et que `/health` indique `loaded: true` et, si les images sont activées, `images: true`.

L’installation Windows prépare les moteurs et les bibliothèques GPU sans télécharger les poids des modèles. Téléchargez-les dans l’onglet Modèles ou via l’API. Pour l’installation API seule, `-DownloadModel` active le téléchargement pendant l’installation. Les configurations existantes conservent le modèle local sélectionné jusqu’à ce que vous le changiez.

## Remerciements

TinyStrata est un fork indépendant de [Strata](https://github.com/Niko1221/Strata) et s’appuie largement sur son implémentation. Merci à [Niko](https://github.com/Niko1221) et à la communauté Strata pour le moteur et le travail qui ont rendu TinyStrata possible.

Merci également à [Aaron Flin](https://github.com/aflin) et au [projet MoMoE](https://github.com/aflin/momoe) pour le code du cache KV, d’attention et des experts quantifiés adapté dans TinyStrata.

## Licence

MIT. Voir [LICENSE](LICENSE).

Copyright (c) 2026 Niko1221 and the Strata contributors.

Attribution au projet amont : [NOTICE](NOTICE). GGML : [licence MIT](third_party/ggml/LICENSE).
