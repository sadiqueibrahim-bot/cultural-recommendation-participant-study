from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
CATALOGUE_PATH = APP_DIR / "eligible_training_catalogue.parquet"
BUNDLE_PATH = APP_DIR / "hybrid_model_bundle.joblib"
MANIFEST_PATH = APP_DIR / "prototype_manifest.json"
TAXONOMY_PATH = APP_DIR / "provisional_product_taxonomy_v11.csv"
REGION_OPTIONS_PATH = APP_DIR / "cultural_region_dropdown_options_v1.csv"
PRODUCT_REGION_MAPPING_PATH = APP_DIR / "cultural_region_product_mapping_v1.csv"
IMAGE_LOOKUP_PATH = APP_DIR / "Streamlit_Cloud_Deploy" / "product_image_lookup.csv"

st.set_page_config(
    page_title="Cultural Product Recommender",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 Cultural Product Recommender")
st.write(
    "Explore products through cultural attributes and product similarity. "
    "This research prototype uses a reconstructed hybrid recommendation model."
)


def display_attribute_value(value):
    if value is None:
        return "Unknown"

    if isinstance(value, dict):
        if not value:
            return "Unknown"
        return ", ".join(
            f"{key}: {display_attribute_value(item)}"
            for key, item in value.items()
        )

    if isinstance(value, (list, tuple, set, np.ndarray, pd.Series, pd.Index)):
        if len(value) == 0:
            return "Unknown"
        return ", ".join(display_attribute_value(item) for item in value)

    try:
        if pd.isna(value):
            return "Unknown"
    except (TypeError, ValueError):
        pass

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>"}:
        return "Unknown"

    return text


def load_catalogue(path_string):
    return pd.read_parquet(path_string)


@st.cache_resource
def load_bundle(path_string):
    return joblib.load(path_string)


@st.cache_data
def load_manifest(path_string):
    with open(path_string, "r", encoding="utf-8") as file:
        return json.load(file)


required_files = [CATALOGUE_PATH, BUNDLE_PATH, MANIFEST_PATH, TAXONOMY_PATH]
missing_files = [path.name for path in required_files if not path.is_file()]

if missing_files:
    st.error("Required prototype files are missing: " + ", ".join(missing_files))
    st.stop()

try:
    catalogue = load_catalogue(str(CATALOGUE_PATH))
    bundle = load_bundle(str(BUNDLE_PATH))
    manifest = load_manifest(str(MANIFEST_PATH))
    region_options = pd.read_csv(REGION_OPTIONS_PATH)
    product_region_mapping = pd.read_csv(
        PRODUCT_REGION_MAPPING_PATH,
        dtype={"parent_asin": str},
        keep_default_na=False,
    )

    required_option_columns = {
        "display_order", "cultural_region", "product_count", "limited_catalogue"
    }
    required_mapping_columns = {
        "parent_asin", "matched_single_region", "mapping_status"
    }
    if not required_option_columns.issubset(region_options.columns):
        raise ValueError("Region options file is missing required columns.")
    if not required_mapping_columns.issubset(product_region_mapping.columns):
        raise ValueError("Product region mapping is missing required columns.")
    if region_options["cultural_region"].duplicated().any():
        raise ValueError("Region options contain duplicate region names.")
    if (
        product_region_mapping["parent_asin"].eq("").any()
        or product_region_mapping["parent_asin"].duplicated().any()
    ):
        raise ValueError("Product region mapping has missing or duplicate product IDs.")

    region_options = region_options.sort_values("display_order").reset_index(drop=True)
    approved_regions = region_options["cultural_region"].astype(str).tolist()
    if len(approved_regions) != 24 or len(set(approved_regions)) != 24:
        raise ValueError("Expected 24 unique configured cultural regions.")

    product_region_mapping["matched_single_region"] = (
        product_region_mapping["matched_single_region"].astype(str).str.strip()
    )
    assigned_regions = set(
        product_region_mapping.loc[
            product_region_mapping["matched_single_region"].ne(""),
            "matched_single_region"
        ]
    )
    unexpected_regions = assigned_regions - set(approved_regions)
    if unexpected_regions:
        raise ValueError(
            "Product mapping contains regions not in the dropdown: "
            + ", ".join(sorted(unexpected_regions))
        )

    region_by_product_id = product_region_mapping.set_index(
        "parent_asin"
    )["matched_single_region"]
    catalogue_ids = catalogue["parent_asin"].astype(str)
    if set(catalogue_ids) != set(region_by_product_id.index):
        raise ValueError("Catalogue and region mapping product IDs do not match.")

    catalogue["matched_single_region"] = (
        catalogue_ids.map(region_by_product_id).fillna("")
    )
    taxonomy = pd.read_csv(TAXONOMY_PATH, dtype={"parent_asin": str})
    taxonomy_columns = {"parent_asin", "provisional_product_category"}
    if not taxonomy_columns.issubset(taxonomy.columns):
        raise ValueError("Taxonomy CSV is missing required columns.")
    if taxonomy["parent_asin"].isna().any() or taxonomy["parent_asin"].duplicated().any():
        raise ValueError("Taxonomy product IDs are missing or duplicated.")
    taxonomy["provisional_product_category"] = (
        taxonomy["provisional_product_category"].astype("string").str.strip()
    )
    if (
        taxonomy["provisional_product_category"].isna().any()
        or taxonomy["provisional_product_category"].eq("").any()
    ):
        raise ValueError("Taxonomy contains missing or empty product categories.")
    category_map = taxonomy.set_index("parent_asin")["provisional_product_category"]
    catalogue["provisional_product_category"] = (
        catalogue["parent_asin"].astype(str).map(category_map)
    )
    if catalogue["provisional_product_category"].isna().any():
        raise ValueError("Some catalogue products have no mapped product category.")
except Exception as exc:
    st.error(f"Could not load the prototype artefacts: {exc}")
    st.stop()


# Optional product image lookup. Images are matched by parent_asin.
image_url_by_product = {}

try:
    if IMAGE_LOOKUP_PATH.is_file():
        image_lookup = pd.read_csv(
            IMAGE_LOOKUP_PATH,
            dtype={"parent_asin": str},
            keep_default_na=False,
        )

        required_image_columns = {"parent_asin", "image_url"}
        if required_image_columns.issubset(image_lookup.columns):
            image_lookup = image_lookup[
                image_lookup["parent_asin"].ne("")
                & image_lookup["image_url"].ne("")
            ].drop_duplicates("parent_asin", keep="first")

            image_url_by_product = dict(
                zip(image_lookup["parent_asin"], image_lookup["image_url"])
            )
            st.caption(
                f"Product images available: {len(image_url_by_product):,}"
            )
        else:
            st.warning(
                "The product image lookup is missing required columns. "
                "Product images are unavailable."
            )
    else:
        st.warning("Product image lookup file not found. Images are unavailable.")

except Exception as image_error:
    st.warning(f"Product images could not be loaded: {image_error}")
    image_url_by_product = {}


if len(catalogue) != bundle.get("train_row_count"):
    st.error("Catalogue row count does not match the model bundle.")
    st.stop()

if catalogue["parent_asin"].astype(str).tolist() != bundle.get("train_product_ids"):
    st.error(
        "Catalogue product order does not match the saved feature matrices. "
        "Please rebuild the bundle and catalogue together."
    )
    st.stop()

if len(bundle["train_families_v3_5"]) != len(catalogue):
    st.error("Product-family labels do not align with the catalogue.")
    st.stop()

selected_page = st.sidebar.radio(
    "Choose interface",
    ["Cultural Product Discovery", "Technical Evaluation"],
    index=0,
    key="app_interface_page",
)

if selected_page == "Technical Evaluation":
    st.success("Catalogue and model bundle loaded; row alignment verified.")

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Training products", f"{len(catalogue):,}")
    metric2.metric("Cultural features", f"{bundle['X_train_weighted'].shape[1]:,}")
    metric3.metric("Title features", f"{bundle['X_train_title'].shape[1]:,}")

    st.caption(
        "Model: "
        + manifest.get("model_name", "Unknown")
        + " · Reconstructed prototype artefacts"
    )
else:
    st.caption("Catalogue loaded and ready for product discovery.")


def recommend_products(
    query_index,
    top_k=5,
    mode="Baseline",
    ranking_model="Hybrid_10pct_family",
    preferred_regions=None,
    preferred_categories=None,
):
    from sklearn.metrics.pairwise import cosine_similarity

    preferred_regions = preferred_regions or []
    preferred_categories = preferred_categories or []

    cultural_scores = cosine_similarity(
        bundle["X_train_weighted"][query_index],
        bundle["X_train_weighted"]
    ).ravel()

    title_scores = cosine_similarity(
        bundle["X_train_title"][query_index],
        bundle["X_train_title"]
    ).ravel()

    query_families = bundle["train_families_v3_5"][query_index]
    family_scores = np.array([
        float(bool(query_families.intersection(product_families))
        )
        for product_families in bundle["train_families_v3_5"]
    ])

    cultural_scores[query_index] = -1
    title_scores[query_index] = -1
    family_scores[query_index] = 0

    cultural_candidates = set(
        np.argsort(cultural_scores)[::-1][:10].tolist()
    )
    if ranking_model == "Baseline (70/30)":
        # Baseline retrieval excludes family matching from candidate
        # selection and scoring, matching the documented 70/30 baseline.
        candidate_pool = cultural_candidates | set(
            list(idx for idx in np.argsort(title_scores)[::-1]
                 if idx != query_index)[:10]
        )
        weights = {"cultural": 0.70, "title": 0.30, "family": 0.0}
    else:
        family_matched = [
            idx for idx in np.argsort(title_scores)[::-1]
            if idx != query_index
            and family_scores[idx] > 0
            and idx not in cultural_candidates
        ]
        candidate_pool = cultural_candidates | set(family_matched[:10])
        weights = {"cultural": 0.63, "title": 0.27, "family": 0.10}

    ranking_scores = (
        weights["cultural"] * cultural_scores
        + weights["title"] * title_scores
        + weights["family"] * family_scores
    )

    region_values = catalogue["matched_single_region"].fillna("").astype(str)
    category_values = catalogue["provisional_product_category"].fillna("").astype(str)

    preference_matches = np.zeros(len(catalogue), dtype=bool)

    region_match = (
        region_values.isin(preferred_regions).to_numpy()
        if preferred_regions
        else None
    )

    category_match = (
        category_values.isin(preferred_categories).to_numpy()
        if preferred_categories
        else None
    )

    if region_match is not None and category_match is not None:
        # When both preference dimensions are selected, a product must
        # satisfy both the region and category criteria.
        preference_matches = region_match & category_match
    elif region_match is not None:
        preference_matches = region_match
    elif category_match is not None:
        preference_matches = category_match

    preference_matches[query_index] = False

    adjusted_scores = ranking_scores.copy()

    if mode == "Cultural Preference" and (
        preferred_regions or preferred_categories
    ):
        # Cultural Preference is a metadata filter: only products that
        # satisfy the selected criteria are eligible for recommendation.
        # Matching products retain their original model ranking scores.
        candidate_pool = set(np.flatnonzero(preference_matches).tolist())
        candidate_pool.discard(query_index)


    ranked_indices = sorted(
        candidate_pool,
        key=lambda idx: adjusted_scores[idx],
        reverse=True
    )[:top_k]

    results = catalogue.iloc[ranked_indices].copy()
    results["cultural_similarity"] = cultural_scores[ranked_indices]
    results["title_similarity"] = title_scores[ranked_indices]
    results["family_match"] = family_scores[ranked_indices]
    results["ranking_score"] = ranking_scores[ranked_indices]
    results["ranking_model"] = ranking_model
    results["adjusted_score"] = adjusted_scores[ranked_indices]
    results["preference_match"] = preference_matches[ranked_indices]

    return results.reset_index(drop=True)


# PARTICIPANT CONSENT GATE
if selected_page == "Cultural Product Discovery":
    if not st.session_state.get("participant_consent_given", False):
        st.title("Participant Information and Consent")

        st.markdown("### Purpose of the study")
        st.write(
            "This prototype is part of an MSc Data Science academic research "
            "project at Kingston University. It explores how culturally "
            "informed product recommendations may support product discovery."
        )

        st.markdown("### What participation involves")
        st.write(
            "You may search for a product, view the recommendations, and "
            "provide ratings about recommendation usefulness, cultural "
            "relevance, and the relevance of individual products. An optional "
            "comment may be provided."
        )

        st.markdown("### Voluntary participation")
        st.write(
            "Participation is voluntary. You may leave the app at any time "
            "before submitting feedback. Choosing not to participate will "
            "not affect you."
        )

        st.markdown("### Privacy")
        st.write(
            "The app does not ask for your name, email address, phone number, "
            "or other personal or sensitive details. Please do not include "
            "information that could identify you in the optional comment. "
            "Feedback is intended for academic research and will be analysed "
            "without identifying respondents by their answers. The hosting "
            "platform may process technical information under its own policies."
        )

        st.markdown("### Feedback storage")
        st.info(
            "Your feedback is securely submitted to our central research "
            "database hosted on Supabase. All feedback collected is strictly "
            "for research purposes, specifically to evaluate the performance, "
            "relevance and cultural effectiveness of the recommendation model."
        )

        st.markdown("### Consent")
        consent_checked = st.checkbox(
            "I have read the information above, understand what this "
            "prototype session involves, and voluntarily agree to continue.",
            key="participant_consent_checkbox",
        )

        if st.button(
            "I agree and want to continue",
            type="primary",
            disabled=not consent_checked,
        ):
            st.session_state["participant_consent_given"] = True
            st.session_state["participant_consent_session_acknowledged"] = True
            st.rerun()

        if st.button("I do not agree"):
            st.session_state["participant_consent_given"] = False
            st.session_state["participant_consent_checkbox"] = False
            st.info(
                "You have not agreed to participate. "
                "You may close this page."
            )

        st.stop()


if selected_page == "Cultural Product Discovery":
    import pandas as pd
    import uuid
    from datetime import datetime, timezone

    st.title("Cultural Product Discovery")
    st.write(
        "Search the catalogue, choose a product, and compare "
        "similar products with culturally relevant recommendations."
    )

    participant_search = st.text_input(
        "Search products",
        placeholder="Try tea, rice, traditional clothing...",
        key="participant_product_search",
    )

    if participant_search.strip():
        participant_matches = catalogue[
            catalogue["title"].fillna("").str.contains(
                participant_search.strip(),
                case=False,
                regex=False,
            )
        ].head(100)
    else:
        participant_matches = catalogue.head(100)

    if participant_matches.empty:
        st.info("No matching products found. Try another search term.")
        st.stop()

    participant_options = (
        participant_matches["parent_asin"]
        .astype(str)
        .drop_duplicates()
        .tolist()
    )

    participant_select_key = "participant_selected_product"

    if st.session_state.get(participant_select_key) not in participant_options:
        st.session_state[participant_select_key] = participant_options[0]

    participant_image_options = participant_options[:10]

    st.markdown("**Matching products**")
    st.caption(
        f"Showing up to 10 images from "
        f"{len(participant_options)} matching products."
    )

    for row_start in range(0, len(participant_image_options), 5):
        card_ids = participant_image_options[row_start:row_start + 5]
        card_columns = st.columns(5)

        for card_position, product_id in enumerate(card_ids):
            product_row = participant_matches.loc[
                participant_matches["parent_asin"].astype(str) == product_id
            ].iloc[0]

            product_title = str(
                product_row.get("title", "Untitled product")
            )
            product_image_url = image_url_by_product.get(product_id, "")

            with card_columns[card_position]:
                if product_image_url:
                    st.image(product_image_url, width=105)
                else:
                    st.caption("Image unavailable")

                short_title = (
                    product_title[:55] + "..."
                    if len(product_title) > 55
                    else product_title
                )
                st.caption(short_title)

                selected_card = (
                    st.session_state[participant_select_key] == product_id
                )

                if st.button(
                    "✓ Selected" if selected_card else "Select",
                    key=f"participant_card_{product_id}",
                    use_container_width=True,
                ):
                    st.session_state[participant_select_key] = product_id
                    st.rerun()

    selected_id = st.selectbox(
        "Or choose from the full matching list",
        options=participant_options,
        index=participant_options.index(
            st.session_state[participant_select_key]
        ),
        format_func=lambda product_id: str(
            participant_matches.loc[
                participant_matches["parent_asin"].astype(str) == product_id,
                "title",
            ].iloc[0]
        )[:180],
        key=participant_select_key,
    )

    selected_matches = catalogue[
        catalogue["parent_asin"].astype(str) == selected_id
    ]

    if selected_matches.empty:
        st.error("The selected product could not be found.")
        st.stop()

    participant_selected_index = int(
        np.flatnonzero(
            catalogue["parent_asin"].astype(str).eq(selected_id).to_numpy()
        )[0]
    )
    participant_product = catalogue.iloc[participant_selected_index]

    st.markdown("### Selected product")

    participant_selected_image = image_url_by_product.get(
        str(participant_product["parent_asin"]), ""
    )

    with st.container(border=True):
        participant_image_col, participant_info_col = st.columns([1, 3])

        with participant_image_col:
            if participant_selected_image:
                st.image(participant_selected_image, width=145)
            else:
                st.caption("No image available.")

        with participant_info_col:
            st.markdown(f"**{participant_product['title']}**")
            st.caption(
                f"Category: {participant_product.get('main_category', 'Not specified')}"
            )

            with st.expander("View cultural attributes"):
                for column in [
                    "country_of_origin_clean",
                    "cultural_region_clean",
                    "ethnic_group_clean",
                    "cultural_category_clean",
                    "traditional_significance_v3",
                    "festival_relevance_v3",
                ]:
                    if column in participant_product.index:
                        label = (
                            column.replace("traditional_significance_v3", "traditional_significance")
                            .replace("festival_relevance_v3", "festival_relevance")
                            .replace("_", " ")
                            .title()
                        )
                        st.write(f"**{label}:**")
                        st.write(display_attribute_value(participant_product[column]))

    st.divider()
    st.markdown("### Cultural preferences")
    st.caption(
        "Preferences are optional. They filter the cultural recommendation "
        "section when selected."
    )

    participant_region_options = sorted(
        catalogue["matched_single_region"]
        .dropna()
        .astype(str)
        .loc[lambda values: values.str.strip() != ""]
        .unique()
        .tolist()
    )

    participant_category_options = sorted(
        catalogue["provisional_product_category"]
        .dropna()
        .astype(str)
        .loc[lambda values: values.str.strip() != ""]
        .unique()
        .tolist()
    )

    participant_regions = st.multiselect(
        "Preferred cultural regions",
        options=participant_region_options,
        key="participant_preferred_regions",
    )

    participant_categories = st.multiselect(
        "Preferred product categories",
        options=participant_category_options,
        key="participant_preferred_categories",
    )

    # Identify each distinct participant query configuration.
    # Streamlit reruns retain the ID while the configuration remains unchanged.
    participant_query_signature = (
        participant_search.strip(),
        str(selected_id),
        tuple(sorted(participant_regions)),
        tuple(sorted(participant_categories)),
    )

    if (
        st.session_state.get("participant_query_signature")
        != participant_query_signature
    ):
        st.session_state["participant_query_signature"] = (
            participant_query_signature
        )
        st.session_state["participant_query_id"] = str(uuid.uuid4())
        st.session_state["participant_query_started_at_utc"] = (
            datetime.now(timezone.utc).isoformat()
        )

    participant_query_id = st.session_state["participant_query_id"]
    participant_query_started_at = (
        st.session_state["participant_query_started_at_utc"]
    )

    if "participant_submitted_query_ids" not in st.session_state:
        st.session_state["participant_submitted_query_ids"] = []

    st.divider()
    st.markdown("### Baseline recommendations")
    st.caption("Recommendations based on cultural and title similarity.")

    try:
        participant_baseline = recommend_products(
            participant_selected_index,
            top_k=5,
            mode="Baseline",
            ranking_model="Baseline (70/30)",
            preferred_regions=[],
            preferred_categories=[],
        )
    except Exception as exc:
        st.error(f"Baseline recommendations could not be generated: {exc}")
        st.stop()

    if participant_baseline.empty:
        st.info("No baseline recommendations were generated.")
    else:
        baseline_columns = st.columns(3)

        for rank, (_, item) in enumerate(
            participant_baseline.iterrows(), start=1
        ):
            with baseline_columns[(rank - 1) % 3]:
                with st.container(border=True):
                    recommendation_image = image_url_by_product.get(
                        str(item["parent_asin"]), ""
                    )

                    if recommendation_image:
                        st.image(recommendation_image, width=115)
                    else:
                        st.caption("No image available.")

                    st.markdown(f"**{rank}. {item['title']}**")
                    st.caption(
                        f"Category: {item.get('main_category', 'Not specified')}"
                    )

                    relevance_key = (
                        f"participant_relevance_baseline_{participant_query_id}_"
                        f"{selected_id}_{str(item['parent_asin'])}"
                    )

                    st.radio(
                        "Product relevance (1–5)",
                        options=[1, 2, 3, 4, 5],
                        index=None,
                        horizontal=True,
                        key=relevance_key,
                        help="1 = Not relevant; 5 = Highly relevant",
                    )

                    with st.expander("Cultural details"):
                        for column in [
                            "country_of_origin_clean",
                            "cultural_region_clean",
                            "ethnic_group_clean",
                            "cultural_category_clean",
                        ]:
                            if column in item.index:
                                st.write(
                                    f"**{column.replace('_', ' ').title()}:**"
                                )
                                st.write(display_attribute_value(item[column]))

    st.divider()
    st.markdown("### Cultural recommendations")
    st.caption(
        "These recommendations use the hybrid model. Selected preferences "
        "restrict the results to matching regions and/or categories."
    )

    try:
        participant_cultural = recommend_products(
            participant_selected_index,
            top_k=5,
            mode="Cultural Preference",
            ranking_model="Hybrid_10pct_family (63/27/10)",
            preferred_regions=participant_regions,
            preferred_categories=participant_categories,
        )
    except Exception as exc:
        st.error(f"Cultural recommendations could not be generated: {exc}")
        st.stop()

    if participant_cultural.empty:
        st.warning(
            "No products matched the selected preferences. "
            "Try removing a region or category."
        )
    else:
        cultural_columns = st.columns(3)

        for rank, (_, item) in enumerate(
            participant_cultural.iterrows(), start=1
        ):
            with cultural_columns[(rank - 1) % 3]:
                with st.container(border=True):
                    recommendation_image = image_url_by_product.get(
                        str(item["parent_asin"]), ""
                    )

                    if recommendation_image:
                        st.image(recommendation_image, width=115)
                    else:
                        st.caption("No image available.")

                    st.markdown(f"**{rank}. {item['title']}**")
                    st.caption(
                        f"Category: {item.get('main_category', 'Not specified')}"
                    )

                    relevance_key = (
                        f"participant_relevance_cultural_{participant_query_id}_"
                        f"{selected_id}_{str(item['parent_asin'])}"
                    )

                    st.radio(
                        "Product relevance (1–5)",
                        options=[1, 2, 3, 4, 5],
                        index=None,
                        horizontal=True,
                        key=relevance_key,
                        help="1 = Not relevant; 5 = Highly relevant",
                    )

                    with st.expander("Cultural details"):
                        for column in [
                            "country_of_origin_clean",
                            "cultural_region_clean",
                            "ethnic_group_clean",
                            "cultural_category_clean",
                        ]:
                            if column in item.index:
                                st.write(
                                    f"**{column.replace('_', ' ').title()}:**"
                                )
                                st.write(display_attribute_value(item[column]))

    st.caption(
        "Cultural metadata is provisional and reference-based. "
        "It does not verify a product's origin or cultural authenticity."
    )

    st.divider()
    st.markdown("### Participant feedback")

    if "participant_feedback_records" not in st.session_state:
        st.session_state["participant_feedback_records"] = []

    # Stable anonymous identifiers for this app session.
    if "participant_session_id" not in st.session_state:
        st.session_state["participant_session_id"] = str(uuid.uuid4())

    if "participant_id" not in st.session_state:
        st.session_state["participant_id"] = "P_" + uuid.uuid4().hex[:12].upper()

    with st.form("participant_feedback_form"):
        usefulness = st.selectbox(
            "How useful were the recommendations?",
            [1, 2, 3, 4, 5],
            index=2,
            help="1 = Not useful; 5 = Very useful",
        )

        cultural_relevance = st.selectbox(
            "How culturally relevant were the cultural recommendations?",
            [1, 2, 3, 4, 5],
            index=2,
            help="1 = Not relevant; 5 = Very relevant",
        )

        feedback_comment = st.text_area(
            "Comments or suggestions (optional)",
            max_chars=1500,
        )

        query_already_submitted = (
            participant_query_id
            in st.session_state["participant_submitted_query_ids"]
        )

        feedback_submitted = st.form_submit_button(
            "Feedback already submitted" if query_already_submitted
            else "Submit feedback",
            disabled=query_already_submitted,
        )

    if feedback_submitted:
        if participant_query_id in st.session_state[
            "participant_submitted_query_ids"
        ]:
            st.info("Feedback for this query has already been submitted.")
        elif not st.session_state.get("participant_consent_given", False):
            st.error("Consent has not been confirmed. Feedback was not submitted.")
        else:
            submitted_at = datetime.now(timezone.utc).isoformat()
            participant_id = st.session_state["participant_id"]
            session_id = st.session_state["participant_session_id"]

            overall_feedback = {
                "record_type": "overall_feedback",
                "submitted_at_utc": submitted_at,
                "participant_id": participant_id,
                "query_id": participant_query_id,
                "query_started_at_utc": participant_query_started_at,
                "query_product_id": str(selected_id),
                "selected_product_title": str(participant_product["title"]),
                "search_term": participant_search.strip(),
                "preferred_regions": list(participant_regions),
                "preferred_categories": list(participant_categories),
                "recommendation_counts": {
                    "Baseline (70/30)": int(len(participant_baseline)),
                    "Hybrid_10pct_family (63/27/10)": int(len(participant_cultural)),
                },
                "recommendation_usefulness": int(usefulness),
                "cultural_relevance": int(cultural_relevance),
                "comment": feedback_comment.strip(),
            }

            # Preserve the existing individual product-rating fields.
            product_judgements = []

            for model_name, rating_key_prefix, recommendation_frame in [
                ("Baseline (70/30)", "baseline", participant_baseline),
                (
                    "Hybrid_10pct_family (63/27/10)",
                    "cultural",
                    participant_cultural,
                ),
            ]:
                for rank_position, (_, recommended_item) in enumerate(
                    recommendation_frame.iterrows(),
                    start=1,
                ):
                    recommended_id = str(recommended_item["parent_asin"])

                    rating_key = (
                        f"participant_relevance_{rating_key_prefix}_"
                        f"{participant_query_id}_{selected_id}_{recommended_id}"
                    )

                    relevance_rating = st.session_state.get(rating_key)

                    product_judgements.append(
                        {
                            "record_type": "product_judgement",
                            "submitted_at_utc": submitted_at,
                            "participant_id": participant_id,
                            "query_id": participant_query_id,
                            "query_started_at_utc": participant_query_started_at,
                            "query_product_id": str(selected_id),
                            "query_product_title": str(participant_product["title"]),
                            "search_term": participant_search.strip(),
                            "preferred_regions": list(participant_regions),
                            "preferred_categories": list(participant_categories),
                            "recommendation_model": model_name,
                            "recommended_product_id": recommended_id,
                            "recommended_product_title": str(
                                recommended_item.get("title", "")
                            ),
                            "rank_position": int(rank_position),
                            "relevance_rating": (
                                int(relevance_rating)
                                if relevance_rating is not None
                                else None
                            ),
                            "rating_status": (
                                "rated"
                                if relevance_rating is not None
                                else "unrated"
                            ),
                            "recommendation_usefulness": None,
                            "cultural_relevance": None,
                            "comment": None,
                        }
                    )

            feedback_payload = {
                "query_metadata": {
                    "query_id": participant_query_id,
                    "query_started_at_utc": participant_query_started_at,
                    "search_term": participant_search.strip(),
                    "query_product_id": str(selected_id),
                    "preferred_regions": list(participant_regions),
                    "preferred_categories": list(participant_categories),
                    "recommendation_counts": {
                        "Baseline (70/30)": int(len(participant_baseline)),
                        "Hybrid_10pct_family (63/27/10)": int(
                            len(participant_cultural)
                        ),
                    },
                },
                "overall_feedback": overall_feedback,
                "product_judgements": product_judgements,
            }

            try:
                supabase_url = st.secrets["SUPABASE_URL"]
                supabase_secret_key = st.secrets["SUPABASE_SECRET_KEY"]

                from supabase import create_client

                supabase_client = create_client(
                    supabase_url,
                    supabase_secret_key,
                )

                supabase_client.table("participant_feedback").insert(
                    {
                        "session_id": session_id,
                        "feedback_data": feedback_payload,
                        "consent_given": True,
                        "consent_version": "participant-information-v2",
                    }
                ).execute()

                # Mark this query submitted only after database insertion succeeds.
                st.session_state["participant_submitted_query_ids"].append(
                    participant_query_id
                )

                # Keep a session CSV copy only after database insertion succeeds.
                st.session_state["participant_feedback_records"].append(
                    overall_feedback
                )
                st.session_state["participant_feedback_records"].extend(
                    product_judgements
                )

                st.success(
                    "Your feedback has been submitted successfully. "
                    f"{len(product_judgements)} individual product judgements "
                    "were included."
                )

            except Exception as exc:
                st.error(
                    "Your feedback could not be saved to the research database. "
                    "It has not been recorded. Please try again later."
                )
                st.caption(f"Technical detail: {type(exc).__name__}")

    feedback_records = st.session_state["participant_feedback_records"]

    if feedback_records:
        feedback_csv = pd.DataFrame(feedback_records).to_csv(index=False)

        st.download_button(
            "Download session feedback copy (CSV)",
            data=feedback_csv,
            file_name="cultural_recommender_participant_feedback_session_copy.csv",
            mime="text/csv",
        )

    st.caption(
        "The CSV download is a copy of successful submissions made in this "
        "browser session. The central research record is stored separately."
    )

    st.stop()


st.subheader("Explore the training catalogue")

search_text = st.text_input(
    "Search product titles",
    placeholder="For example, tea, rice, traditional clothing...",
)

if search_text.strip():
    matches = catalogue[
        catalogue["title"].fillna("").str.contains(
            search_text.strip(), case=False, regex=False
        )
    ].head(100)
else:
    matches = catalogue.head(100)

if matches.empty:
    st.info("No matching products found. Try another search term.")
    st.stop()

# Prepare the complete matching list for the dropdown.
product_options = (
    matches["parent_asin"]
    .astype(str)
    .drop_duplicates()
    .tolist()
)

if not product_options:
    st.info("No selectable products were found.")
    st.stop()

# Keep the dropdown selection valid when the search term changes.
dropdown_key = "selected_product_dropdown"

if st.session_state.get(dropdown_key) not in product_options:
    st.session_state[dropdown_key] = product_options[0]

# Compact visual picker: first 10 matching products, in search order.
st.markdown("**Choose from the first 10 matching products**")
st.caption(
    f"Showing {min(10, len(product_options))} image cards "
    f"from {len(product_options)} matching products."
)

image_cards = product_options[:10]
image_columns = st.columns(5)

for card_position, product_id in enumerate(image_cards):
    product_row = matches.loc[
        matches["parent_asin"].astype(str) == product_id
    ].iloc[0]

    product_title = str(product_row.get("title", "Untitled product"))
    product_image_url = image_url_by_product.get(product_id, "")

    with image_columns[card_position % 5]:
        if product_image_url:
            st.image(product_image_url, width=105)
        else:
            st.caption("Image unavailable")

        short_title = (
            product_title[:58] + "..."
            if len(product_title) > 58
            else product_title
        )
        st.caption(short_title)

        is_selected = (
            st.session_state[dropdown_key] == product_id
        )

        button_label = "✓ Selected" if is_selected else "Select"

        if st.button(
            button_label,
            key=f"visual_product_{product_id}",
            use_container_width=True,
        ):
            st.session_state[dropdown_key] = product_id
            st.rerun()

# Retain the dropdown for all matching products, including those
# that are not shown in the 10-card visual picker.
selected_id = st.selectbox(
    "Select a product from the full matching list",
    options=product_options,
    index=product_options.index(
        st.session_state[dropdown_key]
    ),
    format_func=lambda product_id: str(
        matches.loc[
            matches["parent_asin"].astype(str) == product_id,
            "title"
        ].iloc[0]
    )[:180],
    key=dropdown_key,
)

selected_matches = catalogue[
    catalogue["parent_asin"].astype(str) == selected_id
]

if selected_matches.empty:
    st.error("The selected product could not be found.")
    st.stop()

selected_index = int(
    np.flatnonzero(
        catalogue["parent_asin"].astype(str).eq(selected_id).to_numpy()
    )[0]
)
selected_product = catalogue.iloc[selected_index]

st.markdown("### Selected product")

selected_image_url = image_url_by_product.get(
    str(selected_product["parent_asin"]), ""
)

with st.container(border=True):
    product_image_col, product_info_col = st.columns([1, 3])

    with product_image_col:
        if selected_image_url:
            st.image(selected_image_url, width=160)
        else:
            st.caption("No image available.")

    with product_info_col:
        st.markdown(f"**{selected_product['title']}**")
        st.caption(f"Product ID: {selected_product['parent_asin']}")
        st.caption(f"Category: {selected_product['main_category']}")

        with st.expander("View cultural attributes"):
            cultural_columns = [
                "country_of_origin_clean",
                "cultural_region_clean",
                "ethnic_group_clean",
                "cultural_category_clean",
                "traditional_significance_v3",
                "festival_relevance_v3",
                "primary_families_v3_5",
            ]
            for column in cultural_columns:
                if column in selected_product.index:
                    st.write(f"**{column.replace('traditional_significance_v3', 'traditional_significance').replace('festival_relevance_v3', 'festival_relevance').replace('_', ' ').title()}:**")
                    st.write(display_attribute_value(selected_product[column]))

st.divider()
st.subheader("Optional Cultural Preference Settings")

ranking_model = st.selectbox(
    "Ranking model",
    ["Baseline (70/30)", "Hybrid_10pct_family (63/27/10)"],
    index=1,
    help=(
        "Baseline ranks with 70% cultural similarity and 30% title similarity. "
        "Hybrid_10pct_family uses 63% cultural similarity, 27% title similarity "
        "and 10% heuristic product-family match."
    ),
)

mode = st.selectbox(
    "Cultural preference mode",
    ["Baseline", "Cultural Preference"],
    help=(
        "Baseline uses the selected ranking model without cultural preference filtering. "
        "Cultural Preference returns only products matching your selected region "
        "and/or product category, then ranks them using the selected model."
    ),
)


def shorten_region_label(value):
    import re

    original = str(value).strip()
    label = original

    # Remove explanatory parenthetical notes and caveats.
    label = re.sub(r"\s*\([^)]*\)", "", label)

    patterns = [
        r";\s*broader .*?$",
        r";\s*manufacturing location stated as [^;,.]+",
        r",?\s*for the stated cotton association.*$",
        r",?\s*as a material-sourcing association only.*$",
        r",?\s*as the stated source of the cotton fibers.*$",
        r",?\s*as a popular-culture association only.*$",
        r",?\s*as a symbolic association only.*$",
        r",?\s*as a geographic/cultural association only.*$",
        r",?\s*as a stated cultural association.*$",
        r",?\s*as a stated .*? association only.*$",
        r",?\s*product origin and manufacturing location are not provided.*$",
        r",?\s*product manufacturing origin is not provided.*$",
        r",?\s*not confirmed as geographic (?:product )?origin.*$",
        r",?\s*specific (?:regional )?(?:origin|region|subregion)"
        r" (?:is )?(?:not established|not provided|not stated|not specified|unknown).*$",
        r",?\s*exact (?:regional )?origin (?:is )?"
        r"(?:not established|not confirmed|not provided|not specified|unknown).*$",
        r",?\s*no specific (?:country|region|subregion).*?$",
    ]

    for pattern in patterns:
        label = re.sub(pattern, "", label, flags=re.IGNORECASE)

    label = re.sub(r"\s+", " ", label).strip(" ,;/:-.")
    lower = label.lower()

    if "afghan" in original.lower() and "turkish" in original.lower() and "manufacturing location stated as india" in original.lower():
        return "Afghan / Turkish Style; India Manufacturing"

    if "afghan" in original.lower() and "turkish" in original.lower() and "manufacturing location stated as india" in original.lower():
        return "Afghan / Turkish Style; India Manufacturing"

    # Preserve multi-region associations rather than collapsing them.
    if "afghanistan" in lower and ("chinese" in lower or "east asian" in lower):
        return "Afghanistan / Central-South Asia / East Asia"
    if "afghan" in lower and "turkish" in lower and "india" in lower:
        return "Afghan / Turkish Style; India Manufacturing"
    if "afghanistan" in lower and "south asia" in lower:
        return "Afghanistan / South Asia"
    if "afghanistan" in lower and "central" in lower and "asia" in lower:
        return "Afghanistan / Central-South Asia"

    if lower.startswith("africa"):
        if "jamaica" in lower or "caribbean" in lower:
            return "Africa / Caribbean"
        if "egypt" in lower and ("north africa" in lower or "north african" in lower):
            return "Africa / Egypt / North Africa"
        if "egypt" in lower:
            return "Africa / Egypt"
        if "north africa" in lower or "north african" in lower:
            return "Africa / North Africa"
        if "west africa" in lower or "west african" in lower:
            return "Africa / West African"
        if "east africa" in lower or "east african" in lower:
            return "Africa / East Africa"
        if "dashiki" in lower:
            return "Africa / Dashiki"
        if "ankara" in lower or "wax-print" in lower:
            return "Africa / West African"
        return "Africa"

    # Named location rules.
    if "aegean" in lower and "izmir" in lower:
        return "Aegean / Izmir"
    if "aegean" in lower and "bodrum" in lower:
        return "Aegean / Bodrum"
    if "aegean" in lower and "turkey" in lower:
        return "Aegean / Turkey"
    if "abruzzo" in lower and "italy" in lower:
        return "Abruzzo, Italy"
    if "acapulco" in lower and "mexico" in lower:
        return "Acapulco, Mexico"
    if "japan" in lower and "china" in lower:
        return "China / Japan"
    if "japan" in lower and "popular-culture" in lower:
        return "Japan"
    if "japan" in lower and "manufacturing origin" in lower:
        return "Japan"
    if "egypt" in lower and "north african" in lower:
        return "Egypt / North Africa"
    if "1960s" in original.lower() and "mod fashion" in lower:
        return "Mod Fashion"
    if "western" in lower and "fashion" in lower and re.search(
        r"\b(?:1920s|1960s|1970s|1980s)\b", original, re.IGNORECASE
    ):
        return "Western Fashion"

    # Remove remaining trailing origin disclaimers.
    label = re.sub(
        r",?\s*(?:but )?(?:the )?(?:product )?"
        r"(?:geographic |manufacturing |exact )?origin "
        r"(?:is )?(?:not established|not confirmed|not provided|not verified|unknown).*$",
        "",
        label,
        flags=re.IGNORECASE
    )
    label = re.sub(r"\s+", " ", label).strip(" ,;/:-.")

    # Limit exceptionally long descriptions without inventing a new location.
    words = label.split()
    if len(words) > 7:
        label = " ".join(words[:7]).rstrip(" ,;/:-.")

    return label or original


def shorten_category_label(value):
    import re

    label = str(value).strip()
    lower = label.lower()

    if "gatsby" in lower:
        return "Gatsby-Inspired Fashion"
    if "flapper" in lower and "jazz age" in lower:
        return "Flapper / Jazz Age"
    if "flapper" in lower and "art deco" in lower:
        return "Flapper / Art Deco"
    if "flapper" in lower:
        return "Flapper Fashion"
    if "jazz age" in lower and "art deco" in lower:
        return "Jazz Age / Art Deco"
    if "jazz age" in lower:
        return "Jazz Age Fashion"
    if "art deco" in lower:
        return "Art Deco Fashion"
    if "roaring twenties" in lower:
        return "Roaring Twenties Fashion"
    if "tailoring" in lower or "menswear" in lower:
        return (
            "British Tailoring"
            if any(term in lower for term in ["british", "english"])
            else "Traditional Tailoring"
        )
    if "mod fashion" in lower:
        return "Mod Fashion"
    if "evening wear" in lower or "evening fashion" in lower:
        return "Evening Wear"

    label = re.sub(r"\b(?:19|20)\d{2}s\b", "", label, flags=re.IGNORECASE)
    label = re.sub(r"\s*\([^)]*\)", "", label)
    label = re.sub(
        r"\b(cultural association only|cultural association|"
        r"named association in the product title|"
        r"without established geographic or ethnic origin|"
        r"not product origin)\b",
        "",
        label,
        flags=re.IGNORECASE,
    )
    label = re.sub(r"\s+", " ", label).strip(" ,;/")

    words = label.split()
    if len(words) > 5:
        label = " ".join(words[:5]).rstrip(" ,;/")

    return label or str(value).strip()


available_regions = region_options["cultural_region"].astype(str).tolist()

available_categories = sorted(
    value
    for value in catalogue["provisional_product_category"].dropna().astype(str).unique()
    if value.strip()
)

preferred_regions = st.multiselect(
    "Cultural regions",
    options=available_regions,
    disabled=(mode == "Baseline"),
    help="Choose one or more provisional regions. Multiple regions use OR logic; if categories are also selected, a product must match both a selected region and a selected category."
)

limited_flags = (
    region_options["limited_catalogue"]
    .astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
)
limited_selected = region_options[
    region_options["cultural_region"].isin(preferred_regions) & limited_flags
]
if not limited_selected.empty:
    limited_details = ", ".join(
        f"{row.cultural_region} ({int(row.product_count)} mapped products)"
        for row in limited_selected.itertuples()
    )
    st.info(
        "Limited catalogue coverage: "
        + limited_details
        + ". Recommendations may be limited."
    )

preferred_categories = st.multiselect(
    "Cultural product categories",
    options=available_categories,
    format_func=shorten_category_label,
    disabled=(mode == "Baseline"),
    help="Choose one or more product categories. Multiple categories use OR logic; when regions are also selected, products must also match a selected region."
)


if mode != "Baseline" and not (preferred_regions or preferred_categories):
    st.info("Select at least one region or category to activate cultural preferences.")

st.caption(
    "Region filters use provisional, reference-based metadata assignments for research. "
    "They do not certify or independently verify a product's origin or cultural authenticity."
)

st.divider()
st.subheader("Top 5 recommendations")
if ranking_model == "Baseline (70/30)":
    st.caption(
        "Ranking weights: 70% cultural similarity + 30% title similarity; "
        "product-family match is excluded from scoring and candidate selection."
    )
else:
    st.caption(
        "Ranking weights: 63% cultural similarity + 27% title similarity "
        "+ 10% heuristic product-family match."
    )

try:
    recommendations = recommend_products(
        selected_index,
        top_k=5,
        mode=mode,
        ranking_model=ranking_model,
        preferred_regions=preferred_regions,
        preferred_categories=preferred_categories,
    )
except Exception as exc:
    st.error(f"Could not generate recommendations: {exc}")
    st.stop()

if recommendations.empty:
    if mode == "Cultural Preference" and (preferred_regions or preferred_categories):
        st.warning(
            "No products matched all the selected cultural preference criteria. "
            "Try another region or category."
        )
    else:
        st.warning("No recommendations were generated for this product.")
else:

    if mode == "Cultural Preference" and (preferred_regions or preferred_categories):
        st.caption(
            "Cultural Preference is active. Only products matching the selected "
            "criteria are included. When both a region and category are selected, "
            "a product must match both. Eligible products are ranked using their "
            "original selected-model scores; no preference score boost is applied."
        )


    recommendation_columns = st.columns(3)

    for rank, (_, item) in enumerate(recommendations.iterrows(), start=1):
        with recommendation_columns[(rank - 1) % 3]:
            with st.container(border=True):
                recommendation_image_url = image_url_by_product.get(
                    str(item["parent_asin"]), ""
                )

                if recommendation_image_url:
                    st.image(recommendation_image_url, width=140)
                else:
                    st.caption("No image available.")

                st.markdown(f"**{rank}. {item['title']}**")
                st.caption(f"Product ID: {item['parent_asin']}")

                st.caption(
                    f"Cultural Similarity: {item['cultural_similarity']:.3f}  |  "
                    f"Title Similarity: {item['title_similarity']:.3f}"
                )

                if ranking_model == "Baseline (70/30)":
                    family_score_text = "Not used"
                else:
                    family_score_text = f"{item['family_match']:.1f}"

                st.caption(
                    f"Family: {family_score_text}  |  "
                    f"Model score: {item['ranking_score']:.3f}"
                )

                if mode == "Cultural Preference" and (
                    preferred_regions or preferred_categories
                ):
                    st.caption("Preference filter: Passed")

                with st.expander("Cultural details"):
                    for column in [
                        "country_of_origin_clean",
                        "cultural_region_clean",
                        "ethnic_group_clean",
                        "cultural_category_clean",
                        "traditional_significance_v3",
                        "festival_relevance_v3",
                    ]:
                        if column in item.index:
                            st.write(f"**{column.replace('traditional_significance_v3', 'traditional_significance').replace('festival_relevance_v3', 'festival_relevance').replace('_', ' ').title()}:**")
                            st.write(display_attribute_value(item[column]))


st.caption(
    "Research prototype. Product-family labels are heuristic and do not "
    "establish cultural authenticity or user preference. "
    "The model selector supports side-by-side exploratory comparison; "
    "formal evaluation metrics should be taken from the documented validation/test runs."
)
