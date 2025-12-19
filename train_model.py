# 模型训练示例代码（train_model.py）
from palmerpenguins import load_penguins
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# 加载数据
df = load_penguins()
df = df.dropna()  # 删除缺失值

# 特征工程（与web应用编码逻辑一致）
df['island_biscoe'] = (df['island'] == 'Biscoe').astype(int)
df['island_dream'] = (df['island'] == 'Dream').astype(int)
df['island_torgerson'] = (df['island'] == 'Torgersen').astype(int)
df['sex_male'] = (df['sex'] == 'male').astype(int)
df['sex_female'] = (df['sex'] == 'female').astype(int)

# 特征和标签
X = df[['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g',
        'island_dream', 'island_torgerson', 'island_biscoe', 'sex_male', 'sex_female']]
y = LabelEncoder().fit_transform(df['species'])  # 编码物种标签

# 训练模型
rfc = RandomForestClassifier(n_estimators=100, random_state=42)
rfc.fit(X, y)

# 保存模型和映射
with open('rfc_model.pkl', 'wb') as f:
    pickle.dump(rfc, f)

# 保存编码映射（对应中文物种名）
species_map = {
    0: ['阿德利企鹅'],
    1: ['巴布亚企鹅'],
    2: ['帽带企鹅']
}
with open('output_uniques.pkl', 'wb') as f:
    pickle.dump(species_map, f)
