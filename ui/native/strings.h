#pragma once

#include <windows.h>

namespace native {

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
        L"ブラウザ版の「モデル管理」でモデルをダウンロードしてから、もう一度開いてください。",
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
        L"Download a model in the browser version’s model manager, then reopen this window.",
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
        L"Noch kein Modell vorhanden",
        L"Laden Sie ein Modell in der Browserversion herunter und öffnen Sie dieses Fenster erneut.",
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
        L"Descarga un modelo en la versión web y vuelve a abrir esta ventana.",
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
        L"Téléchargez un modèle dans la version web, puis rouvrez cette fenêtre.",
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
        L"Baixe um modelo na versão web e abra esta janela novamente.",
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
        L"请先在浏览器版的模型管理中下载模型，然后重新打开此窗口。",
        L"TinyStrata 已在运行。请先在开始菜单中退出 TinyStrata，然后重试。",
        L"与引擎的连接已断开。",
        L"新建对话", L"发送", L"停止", L"正在停止…", L"正在卸载模型…",
        L"重试", L"你", L"思考中…", L"正在回答…", L"已停止",
        L"输入消息", L"按 Enter 发送 · 按 Shift + Enter 换行",
        L"有什么可以帮你的吗？", L"关闭窗口后，此对话将被清除。",
        L"启动失败", L"模型", L"错误"
    };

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

} // namespace native
