package com.lfm3.heliog81

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class ChatSession(
    val id: String,
    var title: String,
    val messages: MutableList<ChatMessage>,
    var updatedAt: Long
)

object ChatStore {
    private const val FILE_NAME = "lfm3_chats.json"

    fun load(context: Context): MutableList<ChatSession> {
        val file = File(context.filesDir, FILE_NAME)
        if (!file.exists()) return mutableListOf()
        return try {
            val arr = JSONArray(file.readText())
            val out = mutableListOf<ChatSession>()
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                val msgArr = obj.optJSONArray("messages") ?: JSONArray()
                val msgs = mutableListOf<ChatMessage>()
                for (j in 0 until msgArr.length()) {
                    val m = msgArr.getJSONObject(j)
                    msgs.add(
                        ChatMessage(
                            isUser = m.optBoolean("isUser", false),
                            content = m.optString("content", ""),
                            stats = m.optString("stats", "")
                        )
                    )
                }
                out.add(
                    ChatSession(
                        id = obj.getString("id"),
                        title = obj.optString("title", "New Chat"),
                        messages = msgs,
                        updatedAt = obj.optLong("updatedAt", System.currentTimeMillis())
                    )
                )
            }
            out
        } catch (_: Exception) {
            mutableListOf()
        }
    }

    fun save(context: Context, chats: List<ChatSession>) {
        val arr = JSONArray()
        for (c in chats) {
            val obj = JSONObject()
            obj.put("id", c.id)
            obj.put("title", c.title)
            obj.put("updatedAt", c.updatedAt)
            val msgArr = JSONArray()
            for (m in c.messages) {
                val mo = JSONObject()
                mo.put("isUser", m.isUser)
                mo.put("content", m.content)
                mo.put("stats", m.stats)
                msgArr.put(mo)
            }
            obj.put("messages", msgArr)
            arr.put(obj)
        }
        File(context.filesDir, FILE_NAME).writeText(arr.toString())
    }
}
