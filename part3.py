from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import MinMaxScaler
import pandas as pd

def create_pseudo_labels(input_path):
    df = pd.read_parquet(input_path)

    # Lấy các đặc trưng quyết định sự leo thang
    features = df[['energy_mean', 'pitch_max', 'zcr']].values
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    # Phân thành 5 mức độ leo thang (0: Rất thấp -> 4: Rất cao)
    kmeans = MiniBatchKMeans(n_clusters=5, random_state=42)
    df['temp_cluster'] = kmeans.fit_predict(features_scaled)

    # Sắp xếp các cụm theo mức độ năng lượng trung bình để gán nhãn 0-1
    cluster_order = df.groupby('temp_cluster')['energy_mean'].mean().sort_values().index
    label_map = {cluster_id: i/4.0 for i, cluster_id in enumerate(cluster_order)}

    df['escalation_score'] = df['temp_cluster'].map(label_map)

    # Lưu dataset cuối cùng để đưa vào Training
    df.to_parquet("final_training_set.parquet", index=False)
    print("Dataset đã sẵn sàng cho Fine-tune với cột 'escalation_score'")

create_pseudo_labels("processed_data/step2_enriched.parquet")