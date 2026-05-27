import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder

# 1. konfigurasi halaman & header
st.set_page_config(page_title="FinTrack Dashboard", layout="wide")
st.title("Dashboard Analisis Finansial Mahasiswa")
st.write("Insight pola pengeluaran dan segmentasi gaya hidup finansial")

# 2. load data dan data preprocessing
@st.cache_data
def load_and_preprocess_data():
    df = pd.read_excel('Student_Spending_Habit.xlsx')
    
    # data cleaning 
    kolom_teks = ['gender', 'year_in_school', 'major', 'preferred_payment_method']
    for col in kolom_teks:
        df[col] = df[col].astype(str).str.lower().str.strip()
        
    df.loc[df['age'] < 15, 'age'] = np.nan
    df['gender'] = df['gender'].replace({
    'f': 'female',
    'm': 'male',
    'nb': 'non-binary'
})
    df['age'] = df['age'].fillna(df['age'].median())
    df['monthly_income'] = df['monthly_income'].fillna(df['monthly_income'].median())
    df['major'] = df['major'].replace('nan', 'unknown')
    df['preferred_payment_method'] = df['preferred_payment_method'].replace('nan', 'unknown')
    df = df.drop_duplicates()
    
    # handling outliers 
    def remove_outliers_iqr(data, column):
        Q1 = data[column].quantile(0.25)
        Q3 = data[column].quantile(0.75)
        IQR = Q3 - Q1
        return data[(data[column] >= Q1 - 1.5 * IQR) & (data[column] <= Q3 + 1.5 * IQR)]
        
    df = remove_outliers_iqr(df, 'monthly_income')
    df = remove_outliers_iqr(df, 'tuition')
    df = remove_outliers_iqr(df, 'age')
    
    # feature engineering 
    kategori_pengeluaran = ['housing', 'food', 'transportation', 'books_supplies',
                            'entertainment', 'personal_care', 'technology',
                            'health_wellness', 'miscellaneous']
    df['total_spending'] = df[kategori_pengeluaran].sum(axis=1)
    df['saving_ratio'] = (df['monthly_income'] - df['total_spending']) / df['monthly_income']
    
    return df, kategori_pengeluaran

df, kategori_pengeluaran = load_and_preprocess_data()

# 3. sidebar 
st.sidebar.header("Penyaringan Data")
selected_gender = st.sidebar.multiselect("Gender", options=df['gender'].unique(), default=df['gender'].unique())
selected_year = st.sidebar.multiselect("Tahun Kuliah", options=df['year_in_school'].unique(), default=df['year_in_school'].unique())

df_filtered = df[(df['gender'].isin(selected_gender)) & (df['year_in_school'].isin(selected_year))]

# 4. visualisasi
    
# baris 1
col_atas1, col_atas2 = st.columns(2)
    
with col_atas1:
    st.markdown("**Metode Pembayaran Pilihan Mahasiswa**")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df_filtered, x='preferred_payment_method', 
                  hue='preferred_payment_method', palette='Set2', legend=False,
                  order=df_filtered['preferred_payment_method'].value_counts().index, ax=ax1)
    ax1.set_xlabel('Metode Pembayaran')
    ax1.set_ylabel('Jumlah Mahasiswa')
    plt.xticks(rotation=15)
    st.pyplot(fig1)
    st.info("**Insight:** Metode pembayaran paling banyak digunakan mahasiswa adalah mobile payment app, disusul credit/debit card dan cash. Hal ini menunjukkan bahwa sebagian besar mahasiswa sudah terbiasa menggunakan metode pembayaran digital.")

with col_atas2:
    st.markdown("**Rata-Rata Pengeluaran per Kategori**")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    rata_pengeluaran = df_filtered[kategori_pengeluaran].mean().sort_values(ascending=False)
    sns.barplot(x=rata_pengeluaran.values, y=rata_pengeluaran.index, 
                hue=rata_pengeluaran.index, palette='magma', legend=False, ax=ax2)
    ax2.set_xlabel('Rata-rata Nominal ($)')
    st.pyplot(fig2)
    st.info("**Insight:** Kategori pengeluaran terbesar mahasiswa berada pada housing, kemudian diikuti food dan technology. Hal ini menunjukkan bahwa kebutuhan tempat tinggal masih menjadi pengeluaran utama mahasiswa.")

st.write("") 

# baris 2
col1, col2 = st.columns(2)
    
with col1:
        st.markdown("**Korelasi Pemasukan vs Total Pengeluaran**")
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=df_filtered, x='monthly_income', y='total_spending', alpha=0.6, color='teal', ax=ax3)
        ax3.set_xlabel('Pemasukan Bulanan ($)')
        ax3.set_ylabel('Total Pengeluaran ($)')
        st.pyplot(fig3)
        st.info("**Insight:** Scatterplot antara monthly income dan total spending menunjukkan bahwa mahasiswa dengan pemasukan lebih tinggi tidak selalu memiliki pengeluaran yang jauh lebih besar. Pola titik yang menyebar menunjukkan variasi pengeluaran yang beragam.")

with col2:
        st.markdown("**Pola Pengeluaran via Metode Pembayaran**")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_filtered, x='preferred_payment_method', y='total_spending', hue='preferred_payment_method', palette='Set2', legend=False, ax=ax2)
        ax2.set_xlabel('Metode Pembayaran')
        ax2.set_ylabel('Total Pengeluaran ($)')
        plt.xticks(rotation=15)
        st.pyplot(fig2)
        st.info("**Insight:** Terlihat perbedaan sebaran total pengeluaran di antara metode pembayaran. Pengguna kartu kredit/debit cenderung memiliki batas atas pengeluaran yang lebih tinggi dibanding cash.")
st.write("") 

    # baris 3
col3, col4 = st.columns(2)
    
with col3:
        st.markdown("**Distribusi Biaya Kuliah (Tuition)**")
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_filtered, x='tuition', color='lightcoral', ax=ax4)
        ax4.set_xlabel('Biaya Kuliah ($)')
        st.pyplot(fig4)
        st.info("**Insight:** Boxplot menunjukkan rentang pengeluaran wajib mahasiswa. Nilai ini penting sebagai baseline algoritma FinTrack untuk memisahkan dana yang bisa dipakai harian vs dana yang harus ditahan.")

with col4:
        st.markdown("**Segmentasi Mahasiswa (Clustering)**")
        df_cluster = df_filtered.copy()
        categorical_cols = df_cluster.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            df_cluster[col] = LabelEncoder().fit_transform(df_cluster[col])
            
        scaled_cols = df_cluster.select_dtypes(include=['int64', 'float64', 'int32']).columns
        
        if len(df_cluster) > 1:
            df_cluster[scaled_cols] = StandardScaler().fit_transform(df_cluster[scaled_cols])
            kmeans = KMeans(n_clusters=2, random_state=42, n_init='auto')
            labels = kmeans.fit_predict(df_cluster)
            
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(df_cluster)
            pca_df = pd.DataFrame(pca_result, columns=['PCA1', 'PCA2'])
            pca_df['Cluster'] = labels
            
            fig4, ax4 = plt.subplots(figsize=(6, 4))
            sns.scatterplot(data=pca_df, x='PCA1', y='PCA2', hue='Cluster', palette='viridis', alpha=0.8, ax=ax4)
            st.pyplot(fig4)
            st.info("**Insight:** Persebaran data mahasiswa setelah direduksi menjadi dua dimensi utama. Terlihat bahwa kedua cluster masih saling berdekatan dan beberapa titik saling bercampur. Hal ini sejalan dengan nilai silhouette score yang relatif rendah, sehingga menunjukkan bahwa pola pengeluaran antar mahasiswa memiliki karakteristik yang cukup mirip.")
            
