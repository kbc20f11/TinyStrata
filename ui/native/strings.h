#pragma once

#include <windows.h>
#include <string>

namespace native {

template<class T>
inline const T& localized(LANGID language, const T& ja, const T& en, const T& de,
                          const T& es, const T& fr, const T& ptBR, const T& zhCN) {
    switch (PRIMARYLANGID(language)) {
    case LANG_JAPANESE:   return ja;
    case LANG_GERMAN:     return de;
    case LANG_SPANISH:    return es;
    case LANG_FRENCH:     return fr;
    case LANG_PORTUGUESE: return ptBR;
    case LANG_CHINESE:    return zhCN;
    default:              return en;
    }
}

struct Labels {
    const wchar_t* starting;
    const wchar_t* loading;
    const wchar_t* ready;
    const wchar_t* empty;
    const wchar_t* emptyHelp;
    const wchar_t* busy;
    const wchar_t* disconnected;
    const wchar_t* newChat;
    const wchar_t* send;
    const wchar_t* stop;
    const wchar_t* stopping;
    const wchar_t* closing;
    const wchar_t* retry;
    const wchar_t* you;
    const wchar_t* thinking;
    const wchar_t* generating;
    const wchar_t* stopped;
    const wchar_t* hint;
    const wchar_t* enterHint;
    const wchar_t* welcome;
    const wchar_t* session;
    const wchar_t* failed;
    const wchar_t* model;
    const wchar_t* error;
};

inline const Labels& labels(LANGID language = GetUserDefaultUILanguage()) {
    static constexpr Labels ja{
        L"TinyStrata を起動しています…", L"モデルを読み込んでいます…", L"準備完了",
        L"まだモデルがありません",
        L"チャットを始めるには、まずモデルをダウンロードしてください。",
        L"既に起動しています。スタートメニューの「TinyStrataを終了」を実行してから再試行してください。",
        L"エンジンとの接続が切れました。",
        L"新しいチャット", L"送信", L"停止", L"停止しています…", L"モデルを解放しています…",
        L"再試行", L"あなた", L"思考中…", L"回答中…", L"停止しました",
        L"メッセージを入力", L"Enter で送信　Shift + Enter で改行",
        L"何をお手伝いしましょうか？", L"会話はこのウィンドウを閉じると消えます",
        L"起動に失敗しました", L"モデル", L"エラー"
    };
    static constexpr Labels en{
        L"Starting TinyStrata…", L"Loading model…", L"Ready",
        L"No models yet",
        L"To start chatting, download a model first.",
        L"TinyStrata is already running. Stop it from the Start menu, then retry.",
        L"Lost connection to the engine.",
        L"New chat", L"Send", L"Stop", L"Stopping…", L"Unloading model…",
        L"Retry", L"You", L"Thinking…", L"Replying…", L"Stopped",
        L"Type a message", L"Enter to send · Shift + Enter for a new line",
        L"How can I help?", L"Closing this window clears the chat.",
        L"Couldn’t start TinyStrata", L"Model", L"Error"
    };
    static constexpr Labels de{
        L"TinyStrata startet…", L"Modell wird geladen…", L"Bereit",
        L"Noch keine Modelle",
        L"Laden Sie zuerst ein Modell herunter, um zu chatten.",
        L"TinyStrata läuft bereits. Beenden Sie es im Startmenü und versuchen Sie es erneut.",
        L"Verbindung zur Engine verloren.",
        L"Neuer Chat", L"Senden", L"Stoppen", L"Wird gestoppt…", L"Modell wird entladen…",
        L"Erneut versuchen", L"Sie", L"Denkt nach…", L"Antwortet…", L"Gestoppt",
        L"Nachricht eingeben", L"Eingabe zum Senden · Umschalt + Eingabe für eine neue Zeile",
        L"Wie kann ich helfen?", L"Beim Schließen des Fensters wird der Chat gelöscht.",
        L"Start fehlgeschlagen", L"Modell", L"Fehler"
    };
    static constexpr Labels es{
        L"Iniciando TinyStrata…", L"Cargando el modelo…", L"Listo",
        L"Aún no hay modelos",
        L"Para empezar a chatear, descarga primero un modelo.",
        L"TinyStrata ya está en ejecución. Ciérralo desde el menú Inicio y vuelve a intentarlo.",
        L"Se perdió la conexión con el motor.",
        L"Nuevo chat", L"Enviar", L"Detener", L"Deteniendo…", L"Liberando el modelo…",
        L"Reintentar", L"Tú", L"Pensando…", L"Respondiendo…", L"Detenido",
        L"Escribe un mensaje", L"Intro para enviar · Mayús + Intro para una nueva línea",
        L"¿En qué puedo ayudarte?", L"Este chat se borra al cerrar la ventana.",
        L"No se pudo iniciar TinyStrata", L"Modelo", L"Error"
    };
    static constexpr Labels fr{
        L"Démarrage de TinyStrata…", L"Chargement du modèle…", L"Prêt",
        L"Aucun modèle pour le moment",
        L"Pour commencer à discuter, téléchargez d’abord un modèle.",
        L"TinyStrata est déjà ouvert. Fermez-le depuis le menu Démarrer et réessayez.",
        L"Connexion au moteur perdue.",
        L"Nouveau chat", L"Envoyer", L"Arrêter", L"Arrêt en cours…", L"Libération du modèle…",
        L"Réessayer", L"Vous", L"Réflexion…", L"Réponse en cours…", L"Arrêté",
        L"Saisissez un message", L"Entrée pour envoyer · Maj + Entrée pour aller à la ligne",
        L"Comment puis-je vous aider ?", L"Fermer la fenêtre efface cette conversation.",
        L"Échec du démarrage", L"Modèle", L"Erreur"
    };
    static constexpr Labels ptBR{
        L"Iniciando o TinyStrata…", L"Carregando o modelo…", L"Pronto",
        L"Ainda não há modelos",
        L"Para começar a conversar, baixe primeiro um modelo.",
        L"O TinyStrata já está em execução. Feche-o pelo menu Iniciar e tente novamente.",
        L"A conexão com o mecanismo foi perdida.",
        L"Novo chat", L"Enviar", L"Parar", L"Parando…", L"Liberando o modelo…",
        L"Tentar de novo", L"Você", L"Pensando…", L"Respondendo…", L"Interrompido",
        L"Digite uma mensagem", L"Enter para enviar · Shift + Enter para uma nova linha",
        L"Como posso ajudar?", L"A conversa é apagada ao fechar a janela.",
        L"Falha ao iniciar o TinyStrata", L"Modelo", L"Erro"
    };
    static constexpr Labels zhCN{
        L"正在启动 TinyStrata…", L"正在加载模型…", L"就绪",
        L"还没有模型",
        L"要开始聊天，请先下载模型。",
        L"TinyStrata 已在运行。请先在开始菜单中退出 TinyStrata，然后重试。",
        L"与引擎的连接已断开。",
        L"新建对话", L"发送", L"停止", L"正在停止…", L"正在释放模型…",
        L"重试", L"你", L"思考中…", L"正在回答…", L"已停止",
        L"输入消息", L"按 Enter 发送 · 按 Shift + Enter 换行",
        L"有什么可以帮你的吗？", L"关闭窗口后，此对话将被清除。",
        L"启动失败", L"模型", L"错误"
    };

    return localized(language, ja, en, de, es, fr, ptBR, zhCN);
}

struct LibraryLabels {
    const wchar_t* manage;
    const wchar_t* openManager;
    const wchar_t* close;
    const wchar_t* download;
    const wchar_t* pause;
    const wchar_t* resume;
    const wchar_t* remove;
    const wchar_t* load;
    const wchar_t* unload;
    const wchar_t* unloading;
    const wchar_t* unloaded;
    const wchar_t* reload;
    const wchar_t* installed;
    const wchar_t* missing;
    const wchar_t* partial;
    const wchar_t* downloading;
    const wchar_t* paused;
    const wchar_t* verifying;
    const wchar_t* failed;
    const wchar_t* loaded;
    const wchar_t* deleteConfirm;
    const wchar_t* activeHint;
    const wchar_t* cancel;
    const wchar_t* models;
};

inline const LibraryLabels& libraryLabels(LANGID language = GetUserDefaultUILanguage()) {
    static constexpr LibraryLabels ja{
        L"モデル管理", L"モデル管理を開く", L"閉じる",
        L"ダウンロード", L"中断", L"再開", L"削除", L"使用する",
        L"モデルを解放", L"モデルを解放しています…", L"モデルを解放しました", L"再読み込み",
        L"導入済み", L"未導入", L"未完了", L"ダウンロード中", L"中断中", L"検証中", L"失敗", L"使用中",
        L"このモデルのファイルを削除しますか？", L"削除するには別のモデルに切り替えてください。",
        L"キャンセル", L"モデル"
    };
    static constexpr LibraryLabels en{
        L"Models", L"Open Models", L"Close",
        L"Download", L"Pause", L"Resume", L"Delete", L"Use model",
        L"Unload model", L"Unloading model…", L"Model unloaded", L"Reload",
        L"Installed", L"Not installed", L"Incomplete", L"Downloading", L"Paused", L"Verifying", L"Failed", L"In use",
        L"Delete the files for this model?", L"Switch to another model before deleting this one.",
        L"Cancel", L"Models"
    };
    static constexpr LibraryLabels de{
        L"Modelle", L"Modelle öffnen", L"Schließen",
        L"Download", L"Pausieren", L"Fortsetzen", L"Löschen", L"Verwenden",
        L"Modell entladen", L"Modell wird entladen…", L"Modell ist entladen", L"Neu laden",
        L"Installiert", L"Nicht installiert", L"Unvollständig", L"Lädt herunter", L"Pausiert", L"Prüfung", L"Fehler", L"In Gebrauch",
        L"Die Dateien dieses Modells löschen?", L"Wechseln Sie vor dem Löschen zu einem anderen Modell.",
        L"Abbrechen", L"Modelle"
    };
    static constexpr LibraryLabels es{
        L"Modelos", L"Abrir Modelos", L"Cerrar",
        L"Descargar", L"Pausar", L"Reanudar", L"Eliminar", L"Usar modelo",
        L"Liberar modelo", L"Liberando el modelo…", L"Modelo liberado", L"Recargar",
        L"Instalado", L"Sin instalar", L"Incompleto", L"Descargando", L"En pausa", L"Verificando", L"Error", L"En uso",
        L"¿Eliminar los archivos de este modelo?", L"Cambia a otro modelo antes de eliminar este.",
        L"Cancelar", L"Modelos"
    };
    static constexpr LibraryLabels fr{
        L"Modèles", L"Ouvrir les modèles", L"Fermer",
        L"Télécharger", L"Pause", L"Reprendre", L"Supprimer", L"Utiliser",
        L"Libérer le modèle", L"Libération du modèle…", L"Modèle libéré", L"Recharger",
        L"Installé", L"Non installé", L"Incomplet", L"Téléchargement", L"En pause", L"Vérification", L"Échec", L"Actif",
        L"Supprimer les fichiers de ce modèle ?", L"Passez à un autre modèle avant de supprimer celui-ci.",
        L"Annuler", L"Modèles"
    };
    static constexpr LibraryLabels ptBR{
        L"Modelos", L"Abrir Modelos", L"Fechar",
        L"Baixar", L"Pausar", L"Retomar", L"Excluir", L"Usar modelo",
        L"Liberar modelo", L"Liberando o modelo…", L"Modelo liberado", L"Recarregar",
        L"Instalado", L"Não instalado", L"Incompleto", L"Baixando", L"Pausado", L"Verificando", L"Falha", L"Em uso",
        L"Excluir os arquivos deste modelo?", L"Mude para outro modelo antes de excluir este.",
        L"Cancelar", L"Modelos"
    };
    static constexpr LibraryLabels zhCN{
        L"模型管理", L"打开模型管理", L"关闭",
        L"下载", L"暂停", L"继续", L"删除", L"使用",
        L"释放模型", L"正在释放模型…", L"模型已释放", L"重新加载",
        L"已安装", L"未安装", L"未完成", L"下载中", L"已暂停", L"验证中", L"失败", L"使用中",
        L"要删除此模型的文件吗？", L"请先切换到其他模型再删除。",
        L"取消", L"模型"
    };
    return localized(language, ja, en, de, es, fr, ptBR, zhCN);
}

// Use the same short descriptions as models.description.* in the web locales.
inline const wchar_t* modelDescription(const std::wstring& id, LANGID language = GetUserDefaultUILanguage()) {
    struct Descriptions {
        const wchar_t *qwen, *qwen4, *gemma, *lfm, *clover, *tiel, *inkling;
    };
    static constexpr Descriptions ja{
        L"一番汎用性が高い、TinyStrataのデフォルトモデル",
        L"高度な推論や長文の読み取りに",
        L"温かみのある会話、自然な語の出力",
        L"最も軽量で高速に動作する、画像は非対応",
        L"会話能力と知能のバランスがよい",
        L"プログラミングの質問に特化",
        L"ループ構造による性能向上",
    };
    static constexpr Descriptions en{
        L"Most versatile, TinyStrata's default model",
        L"For advanced reasoning and reading long texts",
        L"Warm conversation and natural language",
        L"Lightest and fastest, no image support",
        L"Balanced conversation and reasoning",
        L"Specialized in programming questions",
        L"Improved performance through a loop architecture",
    };
    static constexpr Descriptions de{
        L"Vielseitigstes Modell und Standardmodell von TinyStrata",
        L"Für anspruchsvolles Schlussfolgern und das Lesen langer Texte",
        L"Herzliche Gespräche und natürliche Sprache",
        L"Am leichtesten und schnellsten, ohne Bildunterstützung",
        L"Ausgewogene Gespräche und Schlussfolgerungen",
        L"Auf Programmierfragen spezialisiert",
        L"Höhere Leistung durch eine Schleifenarchitektur",
    };
    static constexpr Descriptions es{
        L"El más versátil, modelo predeterminado de TinyStrata",
        L"Para razonamiento avanzado y lectura de textos largos",
        L"Conversación cálida y lenguaje natural",
        L"El más ligero y rápido, sin soporte para imágenes",
        L"Equilibrio entre conversación y razonamiento",
        L"Especializado en preguntas de programación",
        L"Mayor rendimiento gracias a una arquitectura de bucles",
    };
    static constexpr Descriptions fr{
        L"Le plus polyvalent, modèle par défaut de TinyStrata",
        L"Pour le raisonnement avancé et la lecture de textes longs",
        L"Conversation chaleureuse et langage naturel",
        L"Le plus léger et le plus rapide, sans prise en charge des images",
        L"Équilibre entre conversation et raisonnement",
        L"Spécialisé dans les questions de programmation",
        L"Performances accrues grâce à une architecture en boucle",
    };
    static constexpr Descriptions ptBR{
        L"O mais versátil, modelo padrão do TinyStrata",
        L"Para raciocínio avançado e leitura de textos longos",
        L"Conversas acolhedoras e linguagem natural",
        L"O mais leve e rápido, sem suporte a imagens",
        L"Equilíbrio entre conversa e raciocínio",
        L"Especializado em dúvidas de programação",
        L"Melhor desempenho com uma arquitetura em loop",
    };
    static constexpr Descriptions zhCN{
        L"最通用，TinyStrata 的默认模型",
        L"适合高级推理和长文阅读",
        L"温暖的对话与自然的语言表达",
        L"最轻量、速度最快，不支持图片",
        L"对话与推理能力均衡",
        L"专注于编程问题",
        L"通过循环架构提升性能",
    };
    const auto& text = localized(language, ja, en, de, es, fr, ptBR, zhCN);
    if (id == L"qwen3.6-35b-a3b") return text.qwen;
    if (id == L"qwen4-35b-a3b") return text.qwen4;
    if (id == L"gemma-4-26b-a4b-it") return text.gemma;
    if (id == L"lfm2.5-24b-a2b") return text.lfm;
    if (id == L"clover-35b-a3b-preview") return text.clover;
    if (id == L"tiel-coder-35b-a3b") return text.tiel;
    if (id == L"inkling-2-mini") return text.inkling;
    return L"";
}

} // namespace native
