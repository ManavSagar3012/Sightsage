import matplotlib.pyplot as plt
import seaborn as sns
aids = ['White Cane', 'Proposed System']
success_rate = [71, 92]

plt.figure(figsize=(6,4))
sns.barplot(x=aids, y=success_rate, palette='viridis')
plt.title('Navigation Task Success Rate')
plt.ylabel('Success Rate (%)')
plt.ylim(0,100)
plt.show()
