# TinyStrata

[English](README.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [Español](README.es.md) · **Português**

**O TinyStrata é um mecanismo de inferência de alta velocidade em desenvolvimento para modelos MoE da classe 30B, exclusivo para Windows.** Ele é voltado principalmente a PCs equipados com placas de vídeo comuns de **8–24 GB** de VRAM e com **32 GB de RAM do sistema ou menos**. Ele oferece uma API e uma interface de chat opcional.

**Há suporte a GPUs NVIDIA da geração Ampere ou posterior (CUDA) e a GPUs AMD RDNA 4 (HIP/ROCm).**

**Limitação da saída de vídeo AMD:** Ao usar gráficos integrados AMD e uma Radeon separada para inferência, conecte o monitor à Radeon **antes de iniciar o Windows**. A saída de vídeo da placa-mãe ou da GPU integrada está temporariamente sem suporte: outro usuário relatou reinicializações completas do PC, que reproduzimos em nossa máquina de validação. Trocar o cabo após a inicialização não impediu uma nova ocorrência. A causa permanece desconhecida; consulte a [issue nº 10](https://github.com/kbc20f11/TinyStrata/issues/10).

## Por que desenvolvemos o TinyStrata?

Com o aumento dos preços dos componentes, montar um PC de ponta está cada vez mais fora do alcance de muitas pessoas.

Por isso, o TinyStrata foi criado para executar IA localmente em alta velocidade em PCs equipados com placas de vídeo comuns da classe RTX 3060 ou superior. Nosso foco é fazer modelos MoE relativamente pequenos, da classe 30B, rodarem o mais rápido possível.

Nosso principal público são PCs com **8–24 GB de VRAM e 32 GB de RAM do sistema ou menos**. Acreditamos que essa faixa representa as configurações mais frequentes de PCs equipados com placas de vídeo comuns.

Baseado no Strata, o TinyStrata busca usar a memória da GPU de forma eficiente para executar modelos MoE da classe 30B com rapidez, mesmo com VRAM limitada. Nosso objetivo é permitir que você trabalhe com conversas e documentos longos no seu próprio PC.

O desenvolvimento se concentra na inferência local no Windows e no acesso a ela por meio de uma API.

O TinyStrata escolhe automaticamente as configurações de inferência e memória para o seu hardware, para que você possa começar a usar a API sem configurações complicadas nem ajustes manuais.

## Foco de modelos

O [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) continua sendo o modelo padrão pelo equilíbrio entre velocidade, consumo de memória e qualidade das respostas em PCs com placas de vídeo comuns. O TinyStrata se concentra em modelos MoE pequenos e também oferece **suporte ao Gemma 4 26B-A4B-it, ao LFM2.5-24B-A2B e ao Clover-35B-A3B-Preview**.

O **Qwen3.6-35B-A3B UD-IQ3_XXS** usa o [GGUF MTP fixado da Unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf). Os dois arquivos somam aproximadamente **15.0 GB**: modelo de linguagem, incluindo os pesos MTP, de **14.1 GB** e projetor de visão (`mmproj-F16.gguf`) de **0.9 GB**.

O **Gemma 4 26B-A4B-it QAT Q4_0** usa [o modelo e o projetor de visão oficiais do Google](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) com [o assistente MTP QAT correspondente da Unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF/blob/7b92b5b28818151e8669af2e45e88d6086f490dd/mtp-gemma-4-26B-A4B-it.gguf). Os três arquivos somam **15.886 GB**: modelo **14.439 GB**, projetor **1.195 GB** e assistente **0.252 GB**.

O **LFM2.5-24B-A2B Q4_K_M** usa o [GGUF oficial da LiquidAI](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF). Seu único arquivo de modelo de linguagem ocupa **14.53 GB**.

O **Clover-35B-A3B-Preview IQ3_XXS** usa por padrão o [GGUF de AtomicChat](https://huggingface.co/AtomicChat/Clover-35B-A3B-Preview-GGUF/blob/4f7e2918e5315634d9d9720ea4f6e8a9a627a875/Clover-35B-A3B-Preview-AD-IQ3_S-IQ3_XXS.gguf), com **IQ3_XXS em gate/up e IQ3_S em down** dos especialistas. O modelo de linguagem de **15.515 GB** preserva o tokenizador próprio do Clover e seus parâmetros GDN bidirecionais aprendidos. O TinyStrata amplia a capacidade de contexto para **256K**. [O Clover oficial especifica 128K](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview/blob/main/config.json); a qualidade geral das respostas acima de 128K ainda não foi avaliada. O Clover oficial aceita apenas texto; o TinyStrata adiciona imagens reutilizando o projetor Qwen3.6 (**0.899 GB**, **16.414 GB** no total). Se ele já foi baixado para Qwen, é reutilizado. Selecione-o com `run-api.bat --model-family clover`; um novo perfil independente usa a porta **18083** e salva os ajustes em `config-clover.json`.

Os perfis gerenciados do Clover usam geração causal sem rascunhos D0 (`--clover-mode causal --clover-draft 0`) e MT1 (`STRATA_IQ_MT_MIN=1`) como padrão. A configuração de KV do perfil (`--kv-type clover-auto`) seleciona FP8 em GPUs CUDA da geração Ada ou posterior, com 15–25 GiB de VRAM instalada, contexto de 256K e suporte nativo a FP8. As demais configurações usam INT8. Uma configuração explícita de KV tem prioridade. A autoespeculação exata D3 continua opcional (`--clover-mode self-spec --clover-draft 3 --clover-accept exact`); compare sua velocidade com a geração causal no seu hardware antes de ativá-la. O codificador de imagens fica residente na GPU por padrão; `--vision cpu` seleciona CPU e `--vision no` o desativa. Vision aceita geração causal ou autoespeculação exata; difusão e aceitação por limiar exigem `--vision no`. LowConfidence por blocos e a aceitação aproximada por limiar continuam como opções experimentais de ativação explícita; veja as [opções de decodificação](benchmark/README.md#english).

O Clover também oferece busca opcional de repetições: `--clover-lookup N` propõe no máximo **0–7 tokens**, com **0/desativado por padrão**. Copia continuações já presentes na entrada ou no histórico e as verifica com o modelo causal completo e as mesmas penalidades. Exige D0 causal e temperatura 0, e aceita imagens. Teste **3** e **7** nas suas tarefas; veja as [medições e os limites de correspondência](benchmark/results/clover-lookup-20261107.md). Correspondências com menos de oito tokens limitam as propostas a três; propor de quatro a sete exige pelo menos oito tokens correspondentes.

Os motores Qwen, Gemma e LFM usam cache automático de especialistas na VRAM, cálculo de especialistas na CPU a partir da RAM, streaming de pesos durante a entrada e CUDA Graphs. Compartilham a mesma API e permitem trocar o modelo sem reiniciar, com configurações salvas separadamente para cada modelo. Os especialistas selecionados não são omitidos. Também oferecem crescimento automático da memória KV física, sem alterar a capacidade máxima de contexto.

**O suporte ao GPT-OSS foi encerrado.** O modelo não é mais um destino ativo de download, execução ou benchmark. As [medições históricas](benchmark/results/gptoss-adoption-20261110.md) foram preservadas; consulte o [estado e os requisitos para reintrodução](docs/gpt-oss-reintroduction.md).

| Recurso | [Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | [Gemma 4](https://huggingface.co/google/gemma-4-26B-A4B-it) | [LFM2.5](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) | [Clover](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview) |
| --- | --- | --- | --- | --- |
| Contexto máximo | 256K | 256K | 128K | 256K (extensão) |
| Entrada de imagens | Sim; codificador na GPU por padrão | Sim; codificador na GPU por padrão | Não | Sim (extensão TinyStrata; residente na GPU por padrão) |
| MTP | 3 | 3 | Não | Não (autoespeculação exata D3 opcional) |
| Formatos KV | FP32 / INT8 / FP8 nativo | FP16 / INT8 / FP8 nativo (experimental) | FP16 / INT8 / FP8 nativo | FP32 / INT8 / FP8 nativo |
| KV automático (padrão) | FP8 → INT8 | INT8 | FP8 → INT8 | INT8 |

Imagens no Clover são uma extensão do TinyStrata, não um recurso oficial do Clover.

Os cabeçalhos apontam para as fichas oficiais dos modelos. **FP8 → INT8** indica KV FP8 e Attention FP8 nativa (Tensor Cores na NVIDIA, WMMA na AMD RDNA 4) quando a GPU e os kernels compilados permitem, ou INT8 caso contrário. A precisão KV independe da quantização dos pesos GGUF; KV de menor precisão pode alterar a saída em relação a FP32 (Qwen) ou FP16 (Gemma/LFM).

O Gemma usa INT8 por padrão. O FP8 nativo é experimental e pode ser selecionado explicitamente com `run-api.bat --model-family gemma4 --kv-type fp8-mma`.

A **capacidade de contexto automática** usa a VRAM total da GPU, como mostrado abaixo; a VRAM livre determina o tamanho do cache de especialistas. Um valor explícito de `--max-context N` tem prioridade.

| VRAM total (exemplos) | Qwen3.6 / Gemma 4 / Clover | LFM2.5 |
| --- | ---: | ---: |
| 8 GB | 64K | 64K |
| 12 GB | 128K | 128K |
| 16 GB ou mais | 256K | 128K |

As faixas de capacidade consideram diferenças nos valores informados pelo driver, portanto uma placa de 16 GB que informe 15.x GiB ainda seleciona 256K para Qwen, Gemma e Clover.

Se o executável de um modelo adicional não estiver disponível, veja as [instruções de compilação manual](README.md#model-focus).

## Como instalar

Execute um dos dois instaladores no PowerShell de 64 bits:

**Com interface** ([instalador](install-ui.ps1)): chat em `http://127.0.0.1:3000`, API em `http://127.0.0.1:18080/v1`.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm 'https://raw.githubusercontent.com/kbc20f11/TinyStrata/refs/heads/main/install-ui.ps1' | iex"
```

Use o mesmo comando para instalar e atualizar. Abra **TinyStrata → Modelos**, baixe um modelo e selecione-o no chat; a instalação da interface não baixa modelos automaticamente.

**Somente API** ([instalador](install.ps1)): a mesma API sem interface.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm 'https://raw.githubusercontent.com/kbc20f11/TinyStrata/refs/heads/main/install.ps1' | iex"
```

Os pesos dos modelos não são baixados automaticamente. Escolha um modelo pela API ou ative o download durante a instalação em uma cópia local com `.\install.ps1 -ModelFamily gemma4 -DownloadModel`.

**Runtime AMD padrão:** instalações e atualizações automáticas usam o **SDK ROCm privado `10.2.0a20260930` (HIP 7.17)** no diretório de trabalho, em vez de um `HIP_PATH` global antigo ou SDK do sistema. `-HipDirectory` ainda permite selecionar explicitamente um SDK personalizado. Os mecanismos e o Vision compartilham arquivos HIP/COMGR/Kpack compatíveis e caminhos verificados das bibliotecas matemáticas do SDK; as atualizações preparam uma geração nativa separada antes de publicar as configurações. Drivers, System32 e o PATH permanente do sistema não são alterados.

O Windows HIP usa a granularidade VMM mínima do driver somente após verificar os três arquivos locais, o runtime carregado e a versão HIP compilada correspondente (7.17 ou posterior). Runtimes antigos, incompatíveis ou não verificados mantêm um **mínimo de alocação de 4 MiB**. Para recuperar os blocos maiores, defina `$env:TINYSTRATA_HIP_VMM_COARSE='1'` antes de iniciar; **qualquer valor não vazio os força**. Remova a variável para restaurar a seleção automática. Somente **HIP verificado com granularidade inferior a 4 MiB** permite **60 segundos** para encerrar normalmente o descarregamento nativo; os outros caminhos mantêm o prazo anterior. A limitação de vídeo AMD acima continua válida. Veja a [validação e as limitações restantes](benchmark/results/hip-runtime-vmm-20261107.md).

A interface opcional em tons de verde oferece os sete idiomas do README, entrada de imagens e estatísticas de geração em tempo real. Em **Sobre → Configurações → Aparência**, escolha **Seguir o sistema** (padrão), **Claro** ou **Escuro**. Este navegador mantém sua escolha após reiniciar.

O instalador com interface para Windows cria um atalho **TinyStrata** na área de trabalho. Abra-o para iniciar ou reutilizar a API e a interface locais e abrir o chat no navegador. O instalador somente com API não cria esse atalho. Você também pode executar este comando ou dar um clique duplo em `run-ui.bat`:

```powershell
& "$env:LOCALAPPDATA\TinyStrata\run-ui.bat"
```

Para a instalação somente com API, use `run-api.bat`:

```powershell
& "$env:LOCALAPPDATA\TinyStrata\run-api.bat" --port 18080
```

### Ferramentas da UI e chats salvos

Use a aba **Modelos** para baixar modelos ou remover os arquivos baixados. O seletor do chat mostra apenas modelos instalados. A exclusão exige confirmação. Mude para outro modelo antes de excluir o ativo. Os arquivos compartilhados necessários para outro modelo são preservados.

Os controles de raciocínio dependem do modelo: Qwen3.6, Clover e Gemma 4 oferecem **Ativado / Desativado**, inicialmente **Ativado**; LFM2.5 fica sempre **Ativado**. Tiel Coder oferece **Desativado / Baixo / Médio / Alto**, inicialmente **Médio** (`xhigh` para Alto). A UI salva a escolha de cada modelo separadamente. Os níveis do [template Sharp](https://huggingface.co/peculiar-ragdoll/Qwen-Sharp-Chat-Templates#setting-reasoning-effort) do Tiel adicionam instruções ao prompt: não são um orçamento numérico de tokens, e Alto não garante uma resposta melhor.

A busca na web fica **ativada por padrão** em uma UI nova e usa **DDGS sem chave API** quando nenhum provedor foi salvo. Desmarque **Busca na web**, ao lado de **Configurações do chat**, para desativá-la; este navegador mantém a escolha após reiniciar para todos os modelos compatíveis. As preferências de ativação, o provedor e as chaves API já salvos são preservados. O provedor, a chave API e a concorrência são definidos nessas configurações. A execução Python no ambiente isolado está sempre disponível quando o modelo precisa dela. Blocos Python concluídos também podem ser executados manualmente com **Executar Python**.

- **Busca:** buscas e leituras de páginas compartilham o limite de 3 consultas web por resposta. Com a busca na web ativada, o modelo pode ler páginas HTTP(S) públicas, sem JavaScript, login ou PDF. A leitura tem limite de 10 segundos e rejeita respostas acima de 512 KiB. O texto retornado tem limite de 20.000 caracteres, com indicação de cortes. As leituras usam cache de 5 minutos, intervalo mínimo de 2 segundos e a concorrência configurada para a busca.
- **Data e hora:** o prompt inicial do sistema da UI inclui a data local e o fuso IANA do relógio do PC, fixados para cada resposta. Esse contexto de data permanece estável durante o mesmo dia local. A data limite de conhecimento do modelo não é a data atual. `get_current_time` fornece a hora exata, opcionalmente em outro fuso IANA. O relógio do PC não é verificado com a hora da internet.
- **Calculadora:** aritmética decimal limitada a 100 algarismos significativos, com indicação de arredondamento, sem iniciar o Pyodide nem instalar dependências. Essas ferramentas pertencem à UI; a inferência apenas pela API não muda.

### Compactação automática do contexto

A opção **Compactar o contexto automaticamente** fica ativada por padrão nas configurações de chat da UI. Antes das respostas e entre rodadas de ferramentas locais, a UI conta o prompt com o tokenizador do modelo atual. Quando o prompt e o espaço reservado para a saída atingem **85%** do contexto, esse modelo resume as conversas antigas. Pelo menos as duas últimas mensagens do usuário e suas respectivas conversas são mantidas integralmente; chamadas de ferramentas e resultados permanecem juntos. As instruções de sistema e ferramentas disponíveis são preservadas.

O resumo acumulado é salvo com o chat no SQLite, e o histórico original completo permanece visível. Editar ou voltar a uma parte resumida invalida o resumo. Falhas ou interrupções não apagam mensagens. Resumos podem omitir detalhes; esta função é separada da quantização KV. Após a compactação, o novo prefixo é processado uma vez antes de os turnos seguintes reutilizarem seu cache KV.

Clique em **KV** no rodapé do chat para abrir um gráfico de rosca do uso do contexto e **Compactar agora**. A compactação manual funciona mesmo com a automática desativada. Os dois últimos intercâmbios do usuário são mantidos na íntegra, e as mensagens e os anexos originais permanecem no SQLite. O contexto compactado é carregado imediatamente, sem acrescentar uma mensagem à conversa.

Ao lado, **Distribuição de especialistas** permite escolher **Auto** ou o **número de especialistas roteados mantidos na GPU**. Os incrementos são adequados ao modelo, com a porcentagem exibida como referência. A aplicação do ajuste recarrega o modelo e salva a escolha para esse modelo. A distribuição real depende da VRAM disponível e do tamanho dos especialistas. Com zero especialistas, os especialistas roteados não ficam residentes no cache GPU; pesos compartilhados, KV e o codificador de imagens continuam usando a GPU.

Sem limite explícito de saída, são reservados até **8K tokens**, no máximo um quarto do contexto. O resumo produz até **2K tokens**, limitado a um oitavo do contexto. Imagens com tamanho codificado desconhecido usam uma estimativa conservadora. Uma mensagem grande demais ainda precisa ser reduzida. `POST /v1/chat/token-count` não gera texto nem altera o cache KV; clientes da API não são compactados automaticamente.

Referências: [Open WebUI](https://docs.openwebui.com/troubleshooting/context-window/) e [Anthropic](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents).


### Trocar de modelo sem reiniciar

`GET /v1/models` lista os modelos compatíveis. Para baixar o Gemma no servidor API em execução e consultar o progresso:

```powershell
$api = 'http://127.0.0.1:18080'
Invoke-RestMethod "$api/v1/models"
Invoke-RestMethod "$api/v1/model/download" -Method Post -ContentType 'application/json' -Body '{"model":"gemma-4-26b-a4b-it"}'
Invoke-RestMethod "$api/v1/model/download?model=gemma-4-26b-a4b-it"
```

Repita a consulta até `state` ser `ready` e então solicite a troca explicitamente. O download de um modelo inativo apenas o prepara, sem ativá-lo:

```powershell
Invoke-RestMethod "$api/v1/model/switch" -Method Post -ContentType 'application/json' -Body '{"model":"gemma-4-26b-a4b-it"}'
Invoke-RestMethod "$api/v1/model/switch"
```

Para iniciar diretamente com o Gemma, execute `run-api.bat --model-family gemma4`; a API usa `http://127.0.0.1:18082/v1`. Para o LFM, substitua `gemma-4-26b-a4b-it` por `lfm2.5-24b-a2b` nos pedidos de download, progresso e troca acima, ou execute `run-api.bat --model-family lfm2` para iniciá-lo diretamente em `http://127.0.0.1:18081/v1`.

Para o Clover, use `clover-35b-a3b-preview` nos mesmos pedidos de download, progresso e troca. A porta da API em execução permanece a mesma.

Consulte `GET /v1/model/switch` até `state` ser `ready`. Para voltar ao Qwen, envie o mesmo pedido com `{"model":"qwen3.6-35b-a3b"}`. Iniciar um download ou uma troca retorna `202`; uma troca durante uma geração retorna `409`, então tente novamente quando ela terminar. Pedidos de inferência durante a troca recebem `503`. A porta e a autenticação não mudam. A seleção vale para a sessão atual do servidor; ao reiniciar, é usado o modelo escolhido no inicializador.

## Velocidade medida — Qwen3.6

**Medição mais recente por capacidade (2026-11-12):** [Os cinco modelos com 24/16/12/8 GB](benchmark/results/rtx-pro-4000-blackwell-sff-20261112.md), usando as rotas KV padrão atuais, reserva real de VRAM e uma inicialização por condição. Inclui geração, entradas de 4K/16K e imagens. Esta medição única permanece separada das comparações históricas de KV com várias repetições abaixo.

Medido em **2026-11-03** no Windows com uma RTX PRO 4000 Blackwell SFF Edition (24 GB), um Ryzen 9 7945HX3D, 64 GB de RAM e o modelo fixo Unsloth MTP UD-IQ3_XXS. O codificador de imagens permaneceu na GPU durante as solicitações pela API. Foram ativados o raciocínio, os padrões de amostragem do modelo na época (temperatura 0.7) e MTP 3. Os blocos de entrada e a distribuição de especialistas foram automáticos; o contexto foi fixado conforme a classe de VRAM. O caminho híbrido de CUDA Graph permaneceu desativado por padrão e os grafos habituais de execução inteiramente na GPU continuaram ativos.

| Condição de memória disponível | Capacidade de contexto | Geração com INT8 | Geração com FP8 nativo | Notas |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 256K | 141.52 tok/s | 134.41 tok/s | Todos os pesos residentes na VRAM |
| Aprox. 16 GB | 256K | 103.69 tok/s | 105.15 tok/s | 8 GiB reservados; cálculo de especialistas na CPU e na GPU |
| Aprox. 12 GB | 128K | 92.89 tok/s | 94.74 tok/s | 12 GiB reservados; cálculo de especialistas na CPU e na GPU |
| Aprox. 8 GB | 64K | 67.17 tok/s | 69.95 tok/s | Cálculo de especialistas na GPU e na CPU |

Os mesmos três textos foram executados duas vezes por configuração FP8/INT8 com os padrões de amostragem do modelo, gerando 128 tokens por solicitação, incluindo o raciocínio. A velocidade é o total de tokens dividido pelo tempo total de decodificação, sem carregamento nem processamento da entrada; o contexto indica capacidade de cache. As linhas com menos memória reservam 8, 12 ou 16 GiB na mesma GPU de 24 GB e usam o contexto dessa classe de VRAM; não são testes de GPUs físicas de 16/12/8 GB.

INT8 e FP8 foram medidos em ordem alternada com quatro inicializações independentes por formato, executando as três entradas duas vezes em cada inicialização e gerando 128 tokens por solicitação; veja os detalhes na [comparação direta](benchmark/results/qwen-kv-direct-20261103.md).

As [comparações de CPU, GPU do Clover e checkpoints baseadas no Basalt](benchmark/results/basalt-adoption-20261105.md#english) usam configurações controladas separadas e não substituem as tabelas históricas de desempenho.

As [medições da fusão GDN do Clover](benchmark/results/gdn-chain-20261105.md#english) comparam execuções repetidas na GPU e o modo híbrido com orçamento fixo de Experts; o Qwen mantém seu caminho padrão.

[A integração dos resultados de CPU no modo híbrido e o ajuste do número de threads com base em medições](benchmark/results/basalt-remaining-20261105.md#english)
são documentados separadamente; as tabelas históricas permanecem inalteradas.

[A escolha de buffers temporários conforme a VRAM disponível](benchmark/results/portable-hybrid-20261105.md#english)
é documentada com medições controladas separadas.

## Velocidade medida — Gemma 4

Medido no mesmo PC Windows com 64 GB de RAM, Gemma 4 26B-A4B-it QAT Q4_0 e o assistente MTP QAT correspondente. O codificador de imagens permaneceu na GPU durante as solicitações pela API. MTP 3, CUDA Graphs e os padrões de raciocínio e amostragem do modelo estavam ativados; o contexto foi fixado conforme a classe de VRAM, enquanto os blocos de entrada e a distribuição de especialistas foram escolhidos automaticamente.

FP8 nativo e INT8 foram medidos em **2026-10-27**.

| VRAM disponível | Capacidade de contexto | INT8 (padrão) | FP8 nativo (experimental) | Observações |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 256K | 115.89 tok/s | 115.46 tok/s | INT8 / FP8: Cálculo de especialistas na GPU |
| Aprox. 16 GB | 256K | 102.83 tok/s | 100.86 tok/s | INT8 / FP8: Cálculo de especialistas na GPU e na CPU |
| Aprox. 12 GB | 128K | 85.53 tok/s | 91.71 tok/s | INT8 / FP8: Cálculo de especialistas na GPU e na CPU |
| Aprox. 8 GB | 64K | 52.98 tok/s | 55.09 tok/s | INT8 / FP8: Cálculo de especialistas na GPU e na CPU |

Os mesmos três textos foram executados duas vezes por configuração FP8/INT8 com os padrões de amostragem do modelo, gerando 128 tokens por solicitação, incluindo o raciocínio. A velocidade é o total de tokens dividido pelo tempo total de decodificação, sem carregamento nem processamento da entrada; o contexto indica capacidade de cache. As linhas com menos memória reservam 8, 12 ou 16 GiB na mesma GPU de 24 GB e usam o contexto dessa classe de VRAM; não são testes de GPUs físicas de 16/12/8 GB.

## Velocidade medida — LFM2.5

Medido no mesmo PC Windows com 64 GB de RAM e o LFM2.5-24B-A2B Q4_K_M oficial, sem MTP ou Vision. CUDA Graphs e os padrões de raciocínio e amostragem do modelo estavam ativados; o contexto foi fixado conforme a classe de VRAM, enquanto os blocos de entrada e a distribuição de especialistas foram escolhidos automaticamente.

FP8 nativo e INT8 foram medidos em **2026-10-27**.

| VRAM disponível | Capacidade de contexto | INT8 | FP8 nativo (padrão) | Observações |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 128K | 143.85 tok/s | 148.61 tok/s | INT8 / FP8: Cálculo de especialistas na GPU |
| Aprox. 16 GB | 128K | 138.14 tok/s | 139.22 tok/s | INT8 / FP8: Cálculo de especialistas na GPU e na CPU |
| Aprox. 12 GB | 128K | 115.61 tok/s | 117.90 tok/s | INT8 / FP8: Cálculo de especialistas na GPU e na CPU |
| Aprox. 8 GB | 64K | 79.74 tok/s | 81.39 tok/s | INT8 / FP8: Cálculo de especialistas na GPU e na CPU |

Os mesmos três textos foram executados duas vezes por configuração FP8/INT8 com os padrões de amostragem do modelo, gerando 128 tokens por solicitação, incluindo o raciocínio. A velocidade é o total de tokens dividido pelo tempo total de decodificação, sem carregamento nem processamento da entrada; o contexto indica capacidade de cache. As linhas com menos memória reservam 8, 12 ou 16 GiB na mesma GPU de 24 GB e usam o contexto dessa classe de VRAM; não são testes de GPUs físicas de 16/12/8 GB.

## Velocidade medida — Clover

Medido em **2026-11-02** no Windows com uma RTX PRO 4000 Blackwell SFF Edition (24 GB), Ryzen 9 7945HX3D e 64 GB de RAM, usando Clover Preview IQ3_XXS. O modo causal D0, o raciocínio e o codificador de imagens residente na GPU estavam ativos. Workers CPU, blocos de entrada e posicionamento de especialistas foram automáticos; o ambiente definiu `STRATA_IQ_MT_MIN=1` e `STRATA_EXP_MODE=8`.

| VRAM disponível | Capacidade de contexto | Geração INT8 | Geração FP8 nativo | Observações |
| --- | ---: | ---: | ---: | --- |
| 24 GB | 256K | 91.61 tok/s | 94.67 tok/s | Especialistas GiB — INT8: 12.34 → 12.34; FP8: 12.34 → 12.34 |
| Aprox. 16 GB | 256K | 58.16 tok/s | 58.17 tok/s | Especialistas GiB — INT8: 6.55–6.60 → 6.07–6.22; FP8: 6.55–6.60 → 6.11–6.19 |
| Aprox. 12 GB | 128K | 51.31 tok/s | 50.89 tok/s | Especialistas GiB — INT8: 3.08–3.18 → 2.80–3.04; FP8: 2.94–3.18 → 2.80–3.04 |
| Aprox. 8 GB | 64K | Instável (3/4 inicializações) | 39.75 tok/s | Especialistas GiB — INT8: 0.00 → 0.00 (3/4); FP8: 0.00 → 0.00; INT8/FP8: especialistas de decodificação na CPU; cálculo denso/entrada em streaming na GPU |

Foram tentadas quatro inicializações independentes por condição KV/VRAM, com as entradas, amostragem e medição de tempo de v1. Os valores numéricos exigem quatro inicializações bem-sucedidas; falhas e resultados mistos são indicados. É uma variante controlada, separada do v1 padrão e do padrão causal D0/INT8 usado na época pelos perfis gerenciados. O cache mostra as alocações reais das inicializações bem-sucedidas: início → após a entrada de 16K. [Resultados completos e condições](benchmark/results/rtx-pro-4000-blackwell-sff.md).

As linhas de memória reduzida reservam e escrevem 8, 12 ou 16 GiB na mesma GPU de 24 GB, com capacidades de contexto de 256K / 256K / 128K / 64K. Não são testes de GPUs físicas de 16/12/8 GB. A seleção automática dos blocos distingue estes resultados do ajuste local anterior com bloco fixo de 2.048 tokens.

## Velocidade medida — AMD Radeon (HIP)

Velocidade em placas Radeon, medida com [tinystrata-bench-v1](benchmark/README.md#english). Cada placa tem sua própria página com o hardware, o driver, o commit do motor, as configurações e todas as colunas: [`benchmark/results/`](benchmark/results/). Valores: geração / entrada 4K / entrada 16K, em tok/s. Os valores do Clover usam a variante exact D3.

**Configurações salvas atuais:** [RX 9060 XT, 2026-11-09 (cinco modelos, uma execução)](benchmark/results/rx-9060-xt.md#current-saved-settings--2026-11-09-one-pass). A tabela abaixo mantém a comparação histórica com o perfil v1 fixo.

| GPU | Qwen3.6 UD-IQ3_XXS | Gemma 4 QAT Q4_0 | LFM2.5 Q4_K_M | Clover IQ3_XXS (exact D3, Vision GPU) |
| --- | ---: | ---: | ---: | ---: |
| [RX 9060 XT](benchmark/results/rx-9060-xt.md) | 82.95 / 895.98 / 808.59 | 78.07 / 2482.20 / 2338.68 | 93.14 / 2062.80 / 1694.56 | 41.67 / 942.27 / 892.94 |
| [RX 9070 XT](benchmark/results/rx-9070-xt.md) | 89.11 / 1056.20 / 1383.33 | 87.81 / 2977.93 / 3667.40 | 102.67 / 2601.75 / 2531.47 | 39.86 / 888.74 / 1215.40 |

Esta medição do Clover usa exact D3/INT8/MT1 com codificador de imagens residente na GPU; D3 não é mais o padrão do aplicativo. Primeira saída / conclusão com imagem: **2.43 / 4.54 s** (RX 9060 XT), **2.61 / 5.47 s** (RX 9070 XT); cache de especialistas: **7.32–8.10 → 7.18–7.95 GiB** (RX 9060 XT), **6.84 → 6.70 GiB** (RX 9070 XT) (início → após entrada de 16K). [Condições e testes de imagens](benchmark/results/rx-9060-xt.md#clover-vision-with-exact-d3-2026-11-01).

**Clover IQ3_XXS — RX 9060 XT (2026-11-01; histórico anterior à atenção compartilhada)**

As mesmas entradas fixas foram medidas com contexto de 128K, crescimento físico do KV, raciocínio ativado, workers CPU/blocos automáticos e quatro inicializações independentes da API por perfil. As linhas exact históricas eram variantes; o causal INT8 é o controle v1 fixo com seus ajustes originais sem Vision. Cache de especialistas: início → após 16K, em GiB.

| Perfil | KV | Geração com entrada curta tok/s | Entrada 4K tok/s | Geração após 4K tok/s | Entrada 16K tok/s | Geração após 16K tok/s | Cache de especialistas GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Causal, padrão (controle) | INT8 | 41.27 | 962.29 | 38.05 | 877.43 | 35.68 | 9.98 → 9.83 |
| Causal, MT1 (controle) | INT8 | 40.64 | 962.21 | 36.99 | 877.58 | 35.77 | 9.98 → 9.83 |
| Autoespeculação exata D3 (opcional) | INT8 | 49.39 | 963.95 | 33.06 | 878.30 | 33.83 | 9.98 → 9.83 |
| Autoespeculação exata D3 | FP8 (opcional) | 46.11 | 959.49 | 28.94 | 872.02 | 18.00 | 9.98 → 9.83 |

Estas são medições históricas de controle, anteriores à atenção compartilhada. Em HIP, o Clover usa causal D0, KV INT8 e MT1 como padrão; exact D3 é opcional. Estes resultados históricos D3 não medem o padrão atual. A difusão por blocos e a aceitação por limiar continuam experimentais. [Ajustes e verificações de qualidade](benchmark/results/rx-9060-xt.md#clover-hip-int8-query-sharing-2026-11-01) / [Comparação IQ3 anterior](benchmark/results/rx-9060-xt.md#clover-iq3-2026-10-31) / [Medições Q4_0 anteriores](benchmark/results/rx-9060-xt.md#clover-causal-and-native-block-diffusion-2026-10-31).

**Clover HIP INT8: consultas de atenção compartilhadas — RX 9060 XT (2026-11-01; antes de Vision, histórico)**

KV INT8; quatro inicializações independentes da API por perfil, em ordem intercalada. A geração curta tem limite de 128 tokens de saída; os testes 4K/16K/64K, de 32. O controle do antigo padrão causal usa a aritmética CPU habitual (MT2); as duas linhas D3 usam MT1. Estas medições são anteriores ao Vision; o codificador de imagens não estava residente. As linhas D3 usam D3/INT8/MT1, que continua como perfil opcional. [Condições, qualidade e resultados](benchmark/results/rx-9060-xt.md#clover-hip-int8-query-sharing-2026-11-01).

| Perfil | Geração curta tok/s | Geração após 4K tok/s | Geração após 16K tok/s | Geração após 64K tok/s | Entrada 64K tok/s | Cache de especialistas GiB: início → 64K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Causal MT2 (antigo padrão/controle) | 41.16 | 38.04 | 36.40 | 24.11 | 662.52 | 9.98 → 9.35 |
| Exact D3 MT1 (sem atenção compartilhada/controle) | 49.78 | 33.35 | 34.11 | 17.51 | 663.12 | 9.98 → 9.35 |
| Exact D3 MT1 (antes de Vision) | 49.49 | 34.87 | 39.30 | 26.62 | 664.65 | 9.98 → 9.35 |

## Qual projeto devo usar?

| Seu objetivo e seu hardware | Projeto |
| --- | --- |
| Você quer inferência do Qwen3.6 / Gemma 4 / LFM2.5 / Clover no **Windows**, com **8–24 GB de VRAM e 32 GB de RAM do sistema ou menos**, como em um PC equipado com uma placa de vídeo comum. | TinyStrata (**somente Windows**, em desenvolvimento) |
| Você tem tanto **uma GPU da classe RTX 3060 ou superior** quanto **64 GB de RAM do sistema ou mais**. | Recomendamos o [Strata (projeto original)](https://github.com/Niko1221/Strata). |
| Você quer uma **interface de chat com estatísticas em tempo real**. | TinyStrata com o [instalador de interface opcional](install-ui.ps1). |

## Como a memória é compartilhada — Qwen3.6

Um modelo MoE contém muitos **especialistas**: redes neurais menores selecionadas para cada token. O TinyStrata mantém o maior número possível de especialistas na memória da GPU (VRAM). Durante a geração, ele pode calcular na CPU os especialistas selecionados que não estão em cache, usando a RAM do sistema. Ao processar lotes de entrada maiores, ele pode, em vez disso, transferir os pesos dos especialistas da RAM por meio de buffers temporários da GPU. Todos os especialistas selecionados pelo modelo participam do cálculo.

Os arquivos de modelo baixados somam cerca de **15.0 GB**: **14.1 GB** para o modelo de linguagem (incluindo os pesos de MTP) e **0.9 GB** para o projetor de visão (`mmproj-F16.gguf`). O modelo de linguagem não precisa caber inteiro na VRAM. A memória da GPU também precisa de espaço para o codificador de visão e os buffers de processamento de imagens, o **cache KV** da conversa, os demais pesos do modelo e os buffers temporários de cálculo:

![Como o TinyStrata compartilha a memória entre a VRAM da GPU e a RAM do sistema](assets/memory-sharing.png)

Este é um diagrama de distribuição no modo padrão de imagens na GPU, não uma partição de tamanho fixo. A cada carregamento do modelo, o TinyStrata inicia e aquece o codificador de visão da GPU antes de carregar o modelo de linguagem; seus pesos e buffers de trabalho aquecidos permanecem residentes. Em seguida, aloca as páginas KV iniciais, os demais pesos e os buffers de trabalho, e dimensiona o cache de especialistas conforme a VRAM livre restante. No Windows, usa o menor valor entre a memória livre informada pelo CUDA e a VRAM dedicada livre informada pelo driver NVIDIA, quando ambos estão disponíveis.

O conteúdo do cache muda conforme os especialistas usados. Com o crescimento KV padrão, conversas curtas deixam mais VRAM para especialistas; conforme a sequência cresce, o cache de especialistas devolve memória ao KV. Novas solicitações mais curtas podem devolver páginas KV não utilizadas ao cache de especialistas. `run-api.bat --kv-whole` aloca toda a capacidade KV antecipadamente; `run-api.bat --kv-grow` restaura o crescimento. Outros aplicativos ainda podem consumir VRAM.

A alocação de especialistas normalmente visa uma margem de 768 MiB. No modo `--kv-whole` do Qwen, como no Strata, quando falta pouco para todos os especialistas do modelo principal caberem na VRAM, ela pode liberar as cópias empacotadas dos pesos Q8, reduzir um buffer de pontuações de Attention quando existente e diminuir a margem para 256 MiB; os especialistas MTP podem executar na CPU. `--vram-reserve-mib N` fixa a reserva explicitamente. Esse é um objetivo na alocação, não uma garantia permanente de memória livre.

Mais especialistas residentes na GPU geralmente significam menos trabalho para a CPU. No modo híbrido, a RAM do sistema também mantém cópias de apoio dos especialistas armazenados em cache na VRAM, portanto adicionar VRAM não reduz o uso de RAM byte por byte. Deixe RAM também para o sistema operacional e outros aplicativos. Uma maior **capacidade de RAM** permite manter os dados do modelo, mas a velocidade também depende da CPU, da largura de banda da RAM e da GPU. A "memória de GPU compartilhada" do Windows é diferente do cálculo deliberado de especialistas na CPU feito pelo TinyStrata.

O cache KV permanece na VRAM; a RAM do sistema armazena os dados dos especialistas para esse mecanismo de transferência de trabalho. Portanto, uma conversa longa ainda precisa de memória de GPU suficiente para seu cache KV.

## Configurações automáticas — Qwen3.6

Novas configurações escolhem KV/Attention e a capacidade de contexto automaticamente. Você não precisa selecionar uma receita para 8 GB, 12 GB ou 16 GB.

No Qwen3.6 e no LFM2.5, uma RTX 3060 seleciona INT8. Ambientes compatíveis com RTX das séries 40/50 e AMD RDNA 4 selecionam FP8 nativo automaticamente; o mecanismo verifica os kernels compilados e os recursos da GPU, além da geração do hardware. Se o FP8 nativo não estiver disponível, o modo automático usa INT8. O Gemma usa INT8 por padrão tanto na NVIDIA quanto na AMD. Isso escolhe um caminho compatível sem executar um teste de velocidade ou qualidade na inicialização.

O mecanismo nativo estima o tamanho dos blocos de entrada na inicialização, escolhendo 512, 1024, 2048 ou 4096 tokens conforme a VRAM livre, a capacidade de contexto e se os especialistas cabem na GPU. Blocos maiores podem reduzir transferências repetidas de pesos da RAM para a GPU durante o processamento da entrada. `run-api.bat --chunk N` fixa o tamanho; `run-api.bat --chunk auto` restaura a seleção automática nativa.

A capacidade de contexto é o limite lógico para a entrada e a saída gerada em conjunto. Por padrão, a memória KV física é alocada conforme a conversa cresce, em vez de reservar toda a capacidade para uma conversa curta. Documentos longos continuam exigindo mais cálculo e, por fim, mais memória KV.

Na capacidade máxima, o KV em INT8 do Qwen ocupa cerca de **0.71 GiB em 64K, 1.42 GiB em 128K e 2.84 GiB em 256K**, incluindo a camada MTP; os demais pesos e buffers de trabalho são adicionais. Nesta implementação, o FP8 nativo usa aproximadamente o mesmo armazenamento KV que o INT8; seu benefício é um caminho de cálculo diferente, em vez de um cache substancialmente menor.

A capacidade de contexto é escolhida com base na VRAM total da GPU; o cache de especialistas é então ajustado à VRAM livre restante no carregamento. Outros aplicativos que usam VRAM deixam espaço para menos especialistas em cache na GPU. A API rejeita entradas que excedem a capacidade de contexto, em vez de truncá-las silenciosamente.

A quantização dos pesos GGUF e a precisão do KV são independentes. O modelo UD-IQ3_XXS selecionado tem pesos comprimidos; INT8 ou FP8 descreve o cache da conversa e seu caminho de Attention. O KV de menor precisão pode alterar as respostas, portanto esses modos não prometem uma saída idêntica à do KV em FP32. A implementação mantém todas as posições visíveis do contexto e todos os especialistas selecionados pelo modelo.

Novas configurações do inicializador usam MTP 3, que propõe vários tokens adiante e os verifica com o modelo principal. Isso pode melhorar a velocidade de geração, mas o ganho depende de quantas propostas são aceitas. A verificação busca preservar o comportamento de decodificação do modelo principal; diferenças nos caminhos de execução numérica ainda podem alterar os tokens, portanto ativar MTP não promete uma saída idêntica à obtida ao desativá-lo.

O MTP oferece suporte tanto à geração gulosa quanto à amostragem baseada em temperatura, incluindo penalidades de repetição, frequência e presença. Nas solicitações com amostragem, o modelo principal faz a amostragem de cada linha de verificação, e apenas o prefixo do rascunho que coincide é aceito.

Qwen e Gemma também oferecem `--lookup-draft N` opcional (**0–7**, máximo de tokens propostos) e `--mtp-auto 0|1` experimental; **ambos usam 0/desativado por padrão**. Lookup copia continuações conhecidas da entrada ou do histórico e verifica cada token com o amostrador e as penalidades existentes do modelo principal, inclusive nas temperaturas normais. Todos os especialistas selecionados são calculados, sem aceitação aproximada nem omissão da parte final. Os padrões são **MTP 3** e as temperaturas **Qwen 1.0 / Gemma 1.0**. O MTP automático não acelera todas as tarefas e permanece desativado. Veja as [medições de desenvolvimento controladas e seus limites](benchmark/results/qwen-gemma-speculation-20261107.md), separadas do benchmark v1 fixo.

Configurações explícitas substituem as escolhas automáticas, e as configurações existentes selecionadas manualmente continuam em vigor. Por exemplo, `run-api.bat --kv-type int8` fixa INT8; `run-api.bat --kv-type auto --max-context auto --expert-vram auto` restaura a seleção automática de KV, contexto e alocação de especialistas.

## Servidor de API

O TinyStrata fornece APIs Chat Completions (`/v1/chat/completions`) e Responses (`/v1/responses`) compatíveis com OpenAI e uma API Messages (`/v1/messages`) compatível com Anthropic, incluindo geração em streaming. Use a interface opcional do TinyStrata, um cliente de API ou uma interface externa.

Configurações novas usam padrões de amostragem próprios de cada modelo. Os valores de cada solicitação têm prioridade; configurações personalizadas salvas são preservadas.

O Qwen3.6 segue as [recomendações oficiais para tarefas gerais no modo de raciocínio](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#best-practices). As tabelas de benchmarks anteriores mantêm a temperatura 0.7 usada nas medições; o protocolo v1 fixo permanece inalterado.

| Configuração | Qwen3.6 | Gemma 4 | LFM2.5 | Clover |
| --- | ---: | ---: | ---: | ---: |
| `temperature` | 1.0 | 1.0 | 0.1 | 0.0 |
| `top_p` | 0.95 | 0.95 | 1.0 | 1.0 |
| `top_k` | 20 | 64 | 50 | 64 |
| `min_p` | 0.0 | 0.0 | 0.0 | 0.0 |
| `presence_penalty` | 1.5 | 0.0 | 0.0 | 0.9 |
| `frequency_penalty` | 0.0 | 0.0 | 0.0 | 0.0 |
| `repetition_penalty` | 1.0 | 1.0 | 1.05 | 1.05 |
| `enable_thinking` | true | true | true (sempre ativado) | true (pode ser desativado) |
| `max_tokens` (incluindo o raciocínio) | 32768 | 32768 | 32768 | 24576 |

Por padrão, a API escuta em `http://127.0.0.1:18080`. Para usar outra porta, execute `run-api.bat --port 18081` na pasta em que o TinyStrata foi instalado.

Para Qwen e Clover, `run-api.bat --vision gpu` processa imagens na GPU (padrão para novas configurações); `--vision cpu` usa a CPU e `--vision no` desativa imagens. `--vision-tokens N` define o limite de tokens de imagem (padrão: 4096). Essas escolhas são salvas e mantidas nas próximas inicializações quando as opções são omitidas.

A API pode iniciar antes que os arquivos de modelo sejam instalados. Com Qwen selecionado, `POST /v1/model/download` com um corpo JSON vazio (`{}`) baixa o [modelo de linguagem fixo Unsloth Qwen3.6-35B-A3B MTP UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf) (14.1 GB, incluindo os pesos de MTP) e seu [projetor de visão](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/blob/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/mmproj-F16.gguf) (0.9 GB), cerca de **15.0 GB no total**. Ele verifica as somas de verificação SHA-256 de ambos os arquivos, extrai o tokenizador e os carrega. `GET /v1/model/download` informa o progresso; downloads interrompidos podem ser retomados. Uma solicitação de download repetida reutiliza a tarefa ativa, e `POST /v1/model/download/cancel` pode cancelar a transferência ou a verificação. A conclusão do download não significa que a inferência está pronta: espere o estado do download se tornar `ready` e `/health` informar `loaded: true` e, com imagens habilitadas, também `images: true`.

A instalação no Windows prepara os motores e as bibliotecas da GPU sem baixar os pesos dos modelos. Baixe-os pela aba Modelos ou pela API. Na instalação somente de API, `-DownloadModel` ativa o download durante a instalação. Configurações existentes mantêm o modelo local selecionado até que você o altere.

## Agradecimentos

O TinyStrata é um fork independente do [Strata](https://github.com/Niko1221/Strata) e se apoia amplamente em sua implementação. Agradecemos a [Niko](https://github.com/Niko1221) e à comunidade Strata pelo mecanismo e pelo trabalho que tornaram o TinyStrata possível.

Agradecemos também a [Aaron Flin](https://github.com/aflin) e ao [projeto MoMoE](https://github.com/aflin/momoe) pelo código de cache KV, atenção e especialistas quantizados adaptado no TinyStrata.

## Licença

MIT. Consulte [LICENSE](LICENSE).

Copyright (c) 2026 Niko1221 and the Strata contributors.

Atribuição ao projeto original: [NOTICE](NOTICE). GGML: [licença MIT](third_party/ggml/LICENSE).
