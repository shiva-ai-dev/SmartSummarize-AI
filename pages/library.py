"""Local document library for folders, favorites, and bookmarks."""
import streamlit as st

from database.db import (
    create_bookmark,
    create_document,
    create_folder,
    delete_bookmark,
    delete_document,
    get_bookmarks,
    get_documents,
    get_folders,
    set_favorite,
)

st.title("🗂️ Document Library")
st.caption("Organize saved documents with folders, favorites, and bookmarks.")

with st.expander("Create a folder"):
    folder_name = st.text_input("Folder name", key="new_folder_name")
    folder_description = st.text_input("Description", key="new_folder_description")
    if st.button("Create folder", key="create_folder"):
        if not folder_name.strip():
            st.warning("Enter a folder name.")
        else:
            try:
                create_folder(folder_name, folder_description)
                st.success("Folder created.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not create folder: {exc}")

folders = get_folders()
folder_options = {"All documents": None, **{folder["name"]: folder["id"] for folder in folders}}
selected_folder = st.selectbox("Filter by folder", list(folder_options))
favorites_only = st.checkbox("Show favorites only")
documents = get_documents(folder_options[selected_folder], favorites_only)

st.subheader(f"Documents ({len(documents)})")
if not documents:
    st.info("No saved documents yet. Documents can be added by future ingestion workflows.")
else:
    for document in documents:
        with st.container(border=True):
            col_main, col_actions = st.columns([4, 1])
            with col_main:
                st.markdown(f"### {document['title']}")
                st.caption(f"{document['source_type']} · updated {document['updated_at']}")
                st.write(document["content"][:500] + ("…" if len(document["content"]) > 500 else ""))
            with col_actions:
                is_favorite = bool(document.get("is_favorite"))
                if st.button("★" if is_favorite else "☆", key=f"favorite_{document['id']}"):
                    set_favorite(document["id"], not is_favorite)
                    st.rerun()
                if st.button("Delete", key=f"delete_document_{document['id']}"):
                    delete_document(document["id"])
                    st.rerun()
            bookmarks = get_bookmarks(document["id"])
            with st.expander(f"Bookmarks ({len(bookmarks)})"):
                for bookmark in bookmarks:
                    st.write(f"Position {bookmark['position']}: {bookmark.get('note') or 'No note'}")
                    if st.button("Remove", key=f"remove_bookmark_{bookmark['id']}"):
                        delete_bookmark(bookmark["id"])
                        st.rerun()
                note = st.text_input("Bookmark note", key=f"bookmark_note_{document['id']}")
                position = st.number_input("Position", min_value=0, value=0, key=f"bookmark_position_{document['id']}")
                if st.button("Add bookmark", key=f"add_bookmark_{document['id']}"):
                    create_bookmark(document["id"], position, note)
                    st.rerun()

st.divider()
st.subheader("Add a document manually")
st.caption("This stores text for organization; uploaded PDFs remain available in the PDF and analysis workflows.")
with st.form("add_document_form"):
    title = st.text_input("Title")
    content = st.text_area("Content", height=120)
    source_type = st.selectbox("Source type", ["PDF", "Text", "URL"])
    folder_id = folder_options[selected_folder]
    if st.form_submit_button("Save document"):
        if not title.strip() or not content.strip():
            st.warning("Title and content are required.")
        else:
            create_document(title, content, source_type=source_type, folder_id=folder_id)
            st.success("Document saved.")
            st.rerun()
