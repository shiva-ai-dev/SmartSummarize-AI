import streamlit as st
from database.db import get_all_summaries, delete_summary, clear_all_summaries
from modules.export_manager import export_summary_to_pdf, export_summary_to_docx

st.title("📚 Summary History & Archive")
st.write("View, search, export, or delete your previous summaries stored securely in SQLite.")

summaries = get_all_summaries()

if not summaries:
    st.info("No saved summaries found yet. Generate a summary from Text, PDF, or URL to see it here!")
else:
    # Search / Filter
    search_query = st.text_input("🔍 Search History", placeholder="Search by title, text, or source type...", key="history_search").lower()

    filtered_summaries = []
    for s in summaries:
        if (
            search_query in (s["title"] or "").lower()
            or search_query in s["original_text"].lower()
            or search_query in s["summary_text"].lower()
            or search_query in s["source_type"].lower()
        ):
            filtered_summaries.append(s)

    st.caption(f"Showing **{len(filtered_summaries)}** of **{len(summaries)}** saved summaries.")

    if st.button("🗑️ Clear Entire History", type="secondary", key="history_clear_request"):
        st.session_state.history_clear_pending = True
    if st.session_state.get("history_clear_pending"):
        st.warning(f"This will permanently delete {len(summaries)} saved summaries.")
        confirm_col, cancel_col = st.columns(2)
        with confirm_col:
            if st.button("Confirm clear history", type="primary", key="history_clear_confirm"):
                clear_all_summaries()
                st.session_state.history_clear_pending = False
                st.success("History cleared successfully!")
                st.rerun()
        with cancel_col:
            if st.button("Cancel", key="history_clear_cancel"):
                st.session_state.history_clear_pending = False
                st.rerun()

    st.divider()

    for item in filtered_summaries:
        with st.expander(f"📌 [{item['source_type']}] {item['title'] or 'Untitled'} — {item['timestamp']}"):
            col_info, col_actions = st.columns([3, 1])
            with col_info:
                st.markdown(f"**Method:** {item['method']} | **Length:** {item['length_mode']}")
                st.markdown(f"**Reduction:** {item['reduction_percent']}% ({item['original_words']} → {item['summary_words']} words)")
            with col_actions:
                if st.button("❌ Delete", key=f"del_{item['id']}"):
                    delete_summary(item["id"])
                    st.success("Summary deleted!")
                    st.rerun()

            st.markdown("#### ✨ Summary:")
            st.write(item["summary_text"])

            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button(
                    label="⬇️ Download TXT",
                    data=item["summary_text"],
                    file_name=f"summary_{item['id']}.txt",
                    mime="text/plain",
                    key=f"dl_txt_{item['id']}",
                )
            with dl2:
                pdf_bytes = export_summary_to_pdf(
                    item["summary_text"],
                    metadata={
                        "source_type": item["source_type"],
                        "method": item["method"],
                        "timestamp": item["timestamp"],
                    },
                )
                st.download_button(
                    label="⬇️ Download PDF",
                    data=pdf_bytes,
                    file_name=f"summary_report_{item['id']}.pdf",
                    mime="application/pdf",
                    key=f"dl_pdf_{item['id']}",
                )
            with dl3:
                try:
                    docx_bytes = export_summary_to_docx(
                        item["summary_text"],
                        metadata={"title": item["title"] or "Summary", "source_type": item["source_type"], "method": item["method"], "timestamp": item["timestamp"]},
                    )
                    st.download_button("⬇️ Download DOCX", data=docx_bytes, file_name=f"summary_report_{item['id']}.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document", key=f"dl_docx_{item['id']}")
                except RuntimeError as exc:
                    st.caption(str(exc))
