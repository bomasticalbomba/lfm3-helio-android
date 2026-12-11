package com.lfm3.heliog81

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView

data class ChatMessage(
    val isUser: Boolean,
    var content: String,
    var stats: String = ""
)

class ChatAdapter(private val items: List<ChatMessage>) :
    RecyclerView.Adapter<ChatAdapter.MsgVH>() {

    class MsgVH(view: View) : RecyclerView.ViewHolder(view) {
        val userBubble: TextView = view.findViewById(R.id.tvUserBubble)
        val copyUserBtn: Button = view.findViewById(R.id.btnCopyUserMsg)
        val assistantContainer: LinearLayout = view.findViewById(R.id.llAssistantContainer)
        val assistantFooter: LinearLayout = view.findViewById(R.id.llAssistantFooter)
        val copyAssistantBtn: Button = view.findViewById(R.id.btnCopyAssistantMsg)
        val statsText: TextView = view.findViewById(R.id.tvStats)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): MsgVH {
        val v = LayoutInflater.from(parent.context).inflate(R.layout.item_message, parent, false)
        return MsgVH(v)
    }

    override fun getItemCount(): Int = items.size

    private fun copyText(button: Button, label: String, text: String) {
        val cm = button.context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText(label, text))
        button.text = "Copied"
        button.postDelayed({ button.text = "Copy" }, 1500)
    }

    override fun onBindViewHolder(holder: MsgVH, position: Int) {
        val item = items[position]
        if (item.isUser) {
            holder.userBubble.visibility = View.VISIBLE
            holder.userBubble.text = item.content
            holder.assistantContainer.visibility = View.GONE
            holder.assistantFooter.visibility = View.GONE
            holder.copyAssistantBtn.visibility = View.GONE
            holder.statsText.visibility = View.GONE

            if (item.content.isNotEmpty()) {
                holder.copyUserBtn.visibility = View.VISIBLE
                holder.copyUserBtn.text = "Copy"
                holder.copyUserBtn.setOnClickListener {
                    copyText(holder.copyUserBtn, "user_message", item.content)
                }
            } else {
                holder.copyUserBtn.visibility = View.GONE
            }
        } else {
            holder.userBubble.visibility = View.GONE
            holder.copyUserBtn.visibility = View.GONE
            holder.assistantContainer.visibility = View.VISIBLE
            renderAssistantSegments(holder.assistantContainer, item.content)

            val hasContent = item.content.isNotEmpty()
            val hasStats = item.stats.isNotEmpty()
            if (hasContent || hasStats) {
                holder.assistantFooter.visibility = View.VISIBLE
                if (hasContent) {
                    holder.copyAssistantBtn.visibility = View.VISIBLE
                    holder.copyAssistantBtn.text = "Copy"
                    holder.copyAssistantBtn.setOnClickListener {
                        copyText(holder.copyAssistantBtn, "ai_reply", item.content)
                    }
                } else {
                    holder.copyAssistantBtn.visibility = View.GONE
                }
                if (hasStats) {
                    holder.statsText.visibility = View.VISIBLE
                    holder.statsText.text = item.stats
                } else {
                    holder.statsText.visibility = View.GONE
                }
            } else {
                holder.assistantFooter.visibility = View.GONE
                holder.copyAssistantBtn.visibility = View.GONE
                holder.statsText.visibility = View.GONE
            }
        }
    }

    private fun renderAssistantSegments(container: LinearLayout, raw: String) {
        container.removeAllViews()
        val ctx = container.context

        if (raw.isEmpty()) {
            val tv = TextView(ctx).apply {
                text = "Thinking..."
                setTextColor(0xFF94A3B8.toInt())
                textSize = 14f
            }
            container.addView(tv)
            return
        }

        val thinkRegex = Regex("<think>([\\s\\S]*?)(</think>|$)")
        var lastIdx = 0
        for (m in thinkRegex.findAll(raw)) {
            if (m.range.first > lastIdx) {
                renderCodeAndProse(container, raw.substring(lastIdx, m.range.first))
            }
            val closed = m.groupValues[2] == "</think>"
            val thinkText = m.groupValues[1].trim()
            addThinkingView(container, thinkText, closed)
            lastIdx = m.range.last + 1
        }
        if (lastIdx < raw.length) {
            renderCodeAndProse(container, raw.substring(lastIdx))
        }
    }

    private fun addThinkingView(container: LinearLayout, thought: String, closed: Boolean) {
        val ctx = container.context
        val box = LinearLayout(ctx).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(0xFF0D121C.toInt())
            setPadding(24, 16, 24, 16)
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply {
                setMargins(0, 8, 0, 12)
            }
        }
        val body = TextView(ctx).apply {
            text = if (thought.isEmpty()) "..." else thought
            setTextColor(0xFF94A3B8.toInt())
            textSize = 12f
            setTextIsSelectable(true)
            setPadding(0, 10, 0, 0)
            visibility = if (closed) View.GONE else View.VISIBLE
        }
        val header = TextView(ctx).apply {
            text = if (closed) {
                "Thought process (tap to show)"
            } else {
                "Thinking..."
            }
            setTextColor(if (closed) 0xFFCBD5E1.toInt() else 0xFF38BDF8.toInt())
            textSize = 12f
            setOnClickListener {
                val show = body.visibility != View.VISIBLE
                body.visibility = if (show) View.VISIBLE else View.GONE
                text = if (closed) {
                    if (show) "Thought process (tap to hide)" else "Thought process (tap to show)"
                } else {
                    "Thinking..."
                }
            }
        }
        box.addView(header)
        box.addView(body)
        container.addView(box)
    }

    private fun renderCodeAndProse(container: LinearLayout, raw: String) {
        val ctx = container.context
        val inflater = LayoutInflater.from(ctx)
        val fenceRegex = Regex("```([a-zA-Z0-9_+-]*)\\n([\\s\\S]*?)(?:```|$)")
        var lastIdx = 0
        for (m in fenceRegex.findAll(raw)) {
            if (m.range.first > lastIdx) {
                val prose = raw.substring(lastIdx, m.range.first).trim()
                if (prose.isNotEmpty()) {
                    container.addView(makeProseView(ctx, prose))
                }
            }
            val lang = m.groupValues[1].ifEmpty { "code" }
            val code = m.groupValues[2].trimEnd('\n')
            val codeView = inflater.inflate(R.layout.item_code_box, container, false)
            codeView.findViewById<TextView>(R.id.tvCodeLang).text = lang
            codeView.findViewById<TextView>(R.id.tvCodeBody).text = code
            val copyBtn = codeView.findViewById<Button>(R.id.btnCopyCode)
            copyBtn.setOnClickListener {
                val cm = ctx.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("code", code))
                copyBtn.text = "Copied"
                copyBtn.postDelayed({ copyBtn.text = "Copy" }, 1500)
            }
            container.addView(codeView)
            lastIdx = m.range.last + 1
        }
        if (lastIdx < raw.length) {
            val prose = raw.substring(lastIdx).trim()
            if (prose.isNotEmpty()) {
                container.addView(makeProseView(ctx, prose))
            }
        }
    }

    private fun makeProseView(ctx: Context, text: String): TextView {
        return TextView(ctx).apply {
            this.text = text
            setTextColor(0xFFE2E8F0.toInt())
            textSize = 15f
            setTextIsSelectable(true)
            setLineSpacing(6f, 1.15f)
            setPadding(0, 4, 0, 8)
        }
    }
}
