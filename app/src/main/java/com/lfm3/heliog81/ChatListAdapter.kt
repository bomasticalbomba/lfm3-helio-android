package com.lfm3.heliog81

import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView

class ChatListAdapter(
    private val items: List<ChatSession>,
    private val onSelect: (ChatSession) -> Unit,
    private val onRename: (ChatSession) -> Unit,
    private val onDelete: (ChatSession) -> Unit
) : RecyclerView.Adapter<ChatListAdapter.RowVH>() {

    class RowVH(view: View) : RecyclerView.ViewHolder(view) {
        val title: TextView = view.findViewById(R.id.tvChatTitle)
        val meta: TextView = view.findViewById(R.id.tvChatMeta)
        val btnRename: Button = view.findViewById(R.id.btnRowRename)
        val btnDelete: Button = view.findViewById(R.id.btnRowDelete)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): RowVH {
        val v = LayoutInflater.from(parent.context).inflate(R.layout.item_chat_row, parent, false)
        return RowVH(v)
    }

    override fun getItemCount(): Int = items.size

    override fun onBindViewHolder(holder: RowVH, position: Int) {
        val item = items[position]
        holder.title.text = item.title
        holder.meta.text = "${item.messages.size} messages"
        holder.itemView.setOnClickListener { onSelect(item) }
        holder.btnRename.setOnClickListener { onRename(item) }
        holder.btnDelete.setOnClickListener { onDelete(item) }
    }
}
