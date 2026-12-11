package com.lfm3.heliog81

import android.app.AlertDialog
import android.content.res.ColorStateList
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.text.Editable
import android.text.TextWatcher
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.Switch
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import java.nio.charset.StandardCharsets
import java.util.UUID
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {

    private lateinit var tvTitle: TextView
    private lateinit var tvStatus: TextView
    private lateinit var btnExitChat: Button
    private lateinit var btnChatMenu: Button
    private lateinit var btnSettings: Button
    private lateinit var btnImport: Button

    private lateinit var llChatListView: LinearLayout
    private lateinit var etSearchChats: EditText
    private lateinit var btnNewChat: Button
    private lateinit var rvChatList: RecyclerView

    private lateinit var llActiveChatView: LinearLayout
    private lateinit var rvMessages: RecyclerView
    private lateinit var etPrompt: EditText
    private lateinit var btnThinkingMode: Button
    private lateinit var btnSend: Button

    private val allChats = mutableListOf<ChatSession>()
    private val filteredChats = mutableListOf<ChatSession>()
    private var activeChat: ChatSession? = null

    private lateinit var chatListAdapter: ChatListAdapter
    private lateinit var messageAdapter: ChatAdapter
    private val worker = Executors.newSingleThreadExecutor()

    private var modelLoaded = false
    private var modelDisplayName = "LFM3 Chat"
    private var isGenerating = false

    private val openModelLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        if (uri != null) loadModelFromUri(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvTitle = findViewById(R.id.tvTitle)
        tvStatus = findViewById(R.id.tvStatus)
        btnExitChat = findViewById(R.id.btnExitChat)
        btnChatMenu = findViewById(R.id.btnChatMenu)
        btnSettings = findViewById(R.id.btnSettings)
        btnImport = findViewById(R.id.btnImport)

        llChatListView = findViewById(R.id.llChatListView)
        etSearchChats = findViewById(R.id.etSearchChats)
        btnNewChat = findViewById(R.id.btnNewChat)
        rvChatList = findViewById(R.id.rvChatList)

        llActiveChatView = findViewById(R.id.llActiveChatView)
        rvMessages = findViewById(R.id.rvMessages)
        etPrompt = findViewById(R.id.etPrompt)
        btnThinkingMode = findViewById(R.id.btnThinkingMode)
        btnSend = findViewById(R.id.btnSend)

        updateThinkingButtonUi()
        btnThinkingMode.setOnClickListener {
            if (!isGenerating) {
                setThinkingModeEnabled(!isThinkingModeEnabled())
                updateThinkingButtonUi()
            }
        }

        allChats.addAll(ChatStore.load(this))

        chatListAdapter = ChatListAdapter(
            items = filteredChats,
            onSelect = { openChat(it) },
            onRename = { promptRenameChat(it) },
            onDelete = { deleteChat(it) }
        )
        rvChatList.layoutManager = LinearLayoutManager(this)
        rvChatList.adapter = chatListAdapter

        rvMessages.layoutManager = LinearLayoutManager(this)
        messageAdapter = ChatAdapter(emptyList())
        rvMessages.adapter = messageAdapter

        btnImport.setOnClickListener { openModelLauncher.launch(arrayOf("*/*")) }
        btnNewChat.setOnClickListener { createNewChat() }
        btnExitChat.setOnClickListener { exitChat() }
        btnChatMenu.setOnClickListener { activeChat?.let { showActiveChatMenu(it) } }
        btnSettings.setOnClickListener { showSettingsDialog() }

        etSearchChats.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {
                refreshFilteredChats()
            }
            override fun afterTextChanged(s: Editable?) {}
        })

        btnSend.setOnClickListener {
            if (isGenerating) Lfm3Native.abortGeneration() else sendMessage()
        }

        refreshFilteredChats()
        showChatListView()
    }

    private fun refreshFilteredChats() {
        val q = etSearchChats.text.toString().trim().lowercase()
        filteredChats.clear()
        val sorted = allChats.sortedByDescending { it.updatedAt }
        for (c in sorted) {
            if (q.isEmpty() ||
                c.title.lowercase().contains(q) ||
                c.messages.any { it.content.lowercase().contains(q) }
            ) {
                filteredChats.add(c)
            }
        }
        chatListAdapter.notifyDataSetChanged()
    }

    private fun showChatListView() {
        activeChat = null
        llChatListView.visibility = View.VISIBLE
        llActiveChatView.visibility = View.GONE
        btnExitChat.visibility = View.GONE
        btnChatMenu.visibility = View.GONE
        tvTitle.text = modelDisplayName
        refreshFilteredChats()
    }

    private fun openChat(chat: ChatSession) {
        if (isGenerating) {
            Lfm3Native.abortGeneration()
            isGenerating = false
            btnSend.text = "Send"
        }
        activeChat = chat
        llChatListView.visibility = View.GONE
        llActiveChatView.visibility = View.VISIBLE
        btnExitChat.visibility = View.VISIBLE
        btnChatMenu.visibility = View.VISIBLE
        tvTitle.text = chat.title
        messageAdapter = ChatAdapter(chat.messages)
        rvMessages.adapter = messageAdapter
        btnSend.isEnabled = modelLoaded
        if (chat.messages.isNotEmpty()) {
            rvMessages.scrollToPosition(chat.messages.size - 1)
        }
    }

    private fun createNewChat() {
        val session = ChatSession(
            id = UUID.randomUUID().toString(),
            title = "New Chat",
            messages = mutableListOf(),
            updatedAt = System.currentTimeMillis()
        )
        allChats.add(0, session)
        ChatStore.save(this, allChats)
        Lfm3Native.resetConversation()
        openChat(session)
    }

    private fun exitChat() {
        if (isGenerating) {
            Lfm3Native.abortGeneration()
            isGenerating = false
            btnSend.text = "Send"
        }
        showChatListView()
    }

    private fun isConfirmDeleteEnabled(): Boolean {
        val prefs = getSharedPreferences("lfm3_prefs", MODE_PRIVATE)
        return prefs.getBoolean("confirm_delete", true)
    }

    private fun setConfirmDeleteEnabled(enabled: Boolean) {
        getSharedPreferences("lfm3_prefs", MODE_PRIVATE)
            .edit()
            .putBoolean("confirm_delete", enabled)
            .apply()
    }

    private fun isThinkingModeEnabled(): Boolean {
        val prefs = getSharedPreferences("lfm3_prefs", MODE_PRIVATE)
        return prefs.getBoolean("thinking_mode", false)
    }

    private fun setThinkingModeEnabled(enabled: Boolean) {
        getSharedPreferences("lfm3_prefs", MODE_PRIVATE)
            .edit()
            .putBoolean("thinking_mode", enabled)
            .apply()
    }

    private fun updateThinkingButtonUi() {
        val on = isThinkingModeEnabled()
        btnThinkingMode.text = if (on) "Thinking: On" else "Thinking: Off"
        btnThinkingMode.setTextColor(if (on) 0xFF7DD3FC.toInt() else 0xFF94A3B8.toInt())
        btnThinkingMode.backgroundTintList = ColorStateList.valueOf(
            if (on) 0xFF0C4A6E.toInt() else 0xFF1E293B.toInt()
        )
        etPrompt.hint = if (on) "Ask anything (Thinking mode on)..." else "Message LFM3..."
    }

    private fun performDeleteChat(chat: ChatSession) {
        val wasActive = (activeChat?.id == chat.id)
        if (wasActive && isGenerating) {
            Lfm3Native.abortGeneration()
            isGenerating = false
            btnSend.text = "Send"
        }
        allChats.removeAll { it.id == chat.id }
        ChatStore.save(this, allChats)
        if (wasActive) {
            Lfm3Native.resetConversation()
            showChatListView()
        } else {
            refreshFilteredChats()
        }
    }

    private fun deleteChat(chat: ChatSession) {
        if (!isConfirmDeleteEnabled()) {
            performDeleteChat(chat)
            return
        }
        AlertDialog.Builder(this)
            .setTitle("Delete chat?")
            .setMessage("Are you sure you wanna delete this chat?")
            .setPositiveButton("Delete") { _, _ -> performDeleteChat(chat) }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun showSettingsDialog() {
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(48, 32, 48, 24)
        }
        val label = TextView(this).apply {
            text = "Ask \"Are you sure you wanna delete this chat?\" before deleting"
            setTextColor(0xFFE2E8F0.toInt())
            textSize = 14f
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val toggle = Switch(this).apply {
            isChecked = isConfirmDeleteEnabled()
            setOnCheckedChangeListener { _, checked -> setConfirmDeleteEnabled(checked) }
        }
        row.addView(label)
        row.addView(toggle)

        AlertDialog.Builder(this)
            .setTitle("Settings")
            .setView(row)
            .setPositiveButton("Done", null)
            .show()
    }

    private fun promptRenameChat(chat: ChatSession) {
        val et = EditText(this).apply {
            setText(chat.title)
            setTextColor(0xFFF1F5F9.toInt())
        }
        AlertDialog.Builder(this)
            .setTitle("Rename Chat")
            .setView(et)
            .setPositiveButton("Save") { _, _ ->
                val next = et.text.toString().trim()
                if (next.isNotEmpty()) {
                    chat.title = next
                    ChatStore.save(this, allChats)
                    if (activeChat?.id == chat.id) tvTitle.text = next
                    refreshFilteredChats()
                }
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun showActiveChatMenu(chat: ChatSession) {
        val opts = arrayOf("New Chat", "Rename This Chat", "Delete This Chat", "Exit Chat")
        AlertDialog.Builder(this)
            .setTitle(chat.title)
            .setItems(opts) { _, which ->
                when (which) {
                    0 -> createNewChat()
                    1 -> promptRenameChat(chat)
                    2 -> deleteChat(chat)
                    3 -> exitChat()
                }
            }
            .show()
    }

    private fun queryDisplayName(uri: Uri): String {
        contentResolver.query(uri, null, null, null, null)?.use { cursor ->
            val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (idx >= 0 && cursor.moveToFirst()) return cursor.getString(idx)
        }
        return "lfm3-1.7b-q4.bin"
    }

    private fun loadModelFromUri(uri: Uri) {
        val name = queryDisplayName(uri)
        tvStatus.text = "Mapping $name..."
        btnImport.isEnabled = false
        btnSend.isEnabled = false

        worker.execute {
            val t0 = System.nanoTime()
            val pfd = contentResolver.openFileDescriptor(uri, "r")
            val rc = if (pfd != null) Lfm3Native.loadFromFd(pfd.detachFd(), 2048) else -1
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0

            runOnUiThread {
                btnImport.isEnabled = true
                if (rc == 0) {
                    modelLoaded = true
                    modelDisplayName = name
                    if (activeChat == null) tvTitle.text = name
                    tvStatus.text = String.format("Ready · Helio G81 NEON · %.0f ms", elapsedMs)
                    btnImport.text = "Switch"
                    btnSend.isEnabled = true
                } else {
                    modelLoaded = false
                    tvStatus.text = "Failed: select a converted .lfm3 binary"
                }
            }
        }
    }

    private fun buildChatMlPrompt(chat: ChatSession, thinkingMode: Boolean): String {
        val sysInstruction = if (thinkingMode) {
            "Think step by step inside <think>...</think> tags before giving your final answer."
        } else {
            "Answer directly and concisely without <think> reasoning blocks."
        }
        val sb = StringBuilder()
        sb.append("<|im_start|>system\n").append(sysInstruction).append("<|im_end|>\n")
        for (m in chat.messages) {
            if (m.isUser) {
                sb.append("<|im_start|>user\n").append(m.content).append("<|im_end|>\n")
            } else if (m.content.isNotEmpty()) {
                sb.append("<|im_start|>assistant\n").append(m.content).append("<|im_end|>\n")
            }
        }
        sb.append("<|im_start|>assistant\n")
        return sb.toString()
    }

    private fun sendMessage() {
        val chat = activeChat ?: return
        val text = etPrompt.text.toString().trim()
        if (!modelLoaded || text.isEmpty() || isGenerating) return

        val thinking = isThinkingModeEnabled()
        etPrompt.setText("")
        if (chat.messages.isEmpty() && chat.title == "New Chat") {
            chat.title = if (text.length > 36) "${text.take(36)}..." else text
            tvTitle.text = chat.title
        }
        chat.messages.add(ChatMessage(isUser = true, content = text))
        chat.updatedAt = System.currentTimeMillis()
        val prompt = buildChatMlPrompt(chat, thinking)
        chat.messages.add(ChatMessage(isUser = false, content = ""))
        val assistantIdx = chat.messages.size - 1
        messageAdapter.notifyItemRangeInserted(assistantIdx - 1, 2)
        rvMessages.scrollToPosition(assistantIdx)
        ChatStore.save(this, allChats)

        isGenerating = true
        btnSend.text = "Stop"

        worker.execute {
            val sb = StringBuilder()
            val stats = Lfm3Native.generate(
                prompt,
                if (thinking) 1024 else 512,
                0.6f,
                0.9f,
                object : TokenCallback {
                    override fun onTokenBytes(bytes: ByteArray) {
                        val piece = String(bytes, StandardCharsets.UTF_8)
                        sb.append(piece)
                        val snapshot = sb.toString()
                        runOnUiThread {
                            chat.messages[assistantIdx].content = snapshot
                            messageAdapter.notifyItemChanged(assistantIdx)
                            rvMessages.scrollToPosition(assistantIdx)
                        }
                    }
                }
            )

            runOnUiThread {
                chat.messages[assistantIdx].stats = stats
                chat.updatedAt = System.currentTimeMillis()
                ChatStore.save(this@MainActivity, allChats)
                messageAdapter.notifyItemChanged(assistantIdx)
                isGenerating = false
                btnSend.text = "Send"
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        Lfm3Native.unload()
        worker.shutdownNow()
    }
}
