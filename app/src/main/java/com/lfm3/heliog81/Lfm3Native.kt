package com.lfm3.heliog81

interface TokenCallback {
    fun onTokenBytes(bytes: ByteArray)
}

object Lfm3Native {
    init {
        System.loadLibrary("lfm3jni")
    }

    external fun loadFromFd(fd: Int, maxSeq: Int): Int
    external fun resetConversation()
    external fun abortGeneration()
    external fun unload()
    external fun generate(
        prompt: String,
        maxNewTokens: Int,
        temp: Float,
        topP: Float,
        callback: TokenCallback
    ): String
}
