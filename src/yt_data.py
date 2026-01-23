# %%
from googleapiclient.discovery import build
from pathlib import Path
from datetime import datetime, timezone, timedelta
import polars as pl
import os
from dotenv import load_dotenv

# %%
# load yt api key
load_dotenv()
api_key = os.getenv("YOUTUBE_API_KEY")

# define important paths
base_dir = Path(__file__).resolve().parent.parent
data_path = base_dir / "data"

# set some configs
min_views = 1500 # for get video from channels that are starting too
max_resu_per_channel = 10 # limit API usage per channel
max_days_old = 365 # for filter out old videos 
max_comments_per_vid = 10

# %%
# function for read the list of yt channels    
def load_channels_list(channels_path):
    with open(channels_path, "r") as f:
        return [line.strip() for line in f if line.strip()]

# fetch recent videos from a channel  
def get_channel_video_id(youtube, channel_id, max_results):
    response = youtube.search().list(
        part="id",
        channelId=channel_id,
        maxResults=max_results,
        order="date",
        type="video",
        videoDuration="medium"
    ).execute()

    return [item["id"]["videoId"] for item in response["items"]]

# fetch video details and statistics
def get_video_details(youtube, video_ids):
    response = youtube.videos().list(
        part="snippet, statistics",
        id=",".join(video_ids)
    ).execute()

    videos = []
    for item in response["items"]:
        videos.append({
            "video_id": item["id"],
            "title": item["snippet"]["title"],
            "description": item["snippet"]["description"],
            "publishedAt": item["snippet"]["publishedAt"],
            "viewCount": int(item["statistics"].get("viewCount", 0)),
            "likeCount": int(item["statistics"].get("likeCount", 0)),
            "commentCount": int(item["statistics"].get("commentCount", 0)),
        })

    return videos

# fetch relevant video comments
def get_video_comments(youtube, video_id, max_comments):
    response = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=max_comments,
        order="relevance",
        textFormat="plainText"
    ).execute()

    comments = []
    for item in response.get("items", []):
        snippet = item["snippet"]["topLevelComment"]["snippet"]
        comments.append({
            "video_id": video_id,
            "comment": snippet["textDisplay"],
            "likeCount": snippet.get("likeCount", 0)
        })

    return comments

# %%
# run requests
if __name__ == '__main__':
    # define current reference time
    now = datetime.now(timezone.utc)
    cutoff_date = now - timedelta(days=max_days_old) # cutoff to filter old videos

    # videos data path
    videos_file = data_path / "videos_data.parquet"
    comments_file = data_path / "comments_data.parquet"
    
    # load existing data and remove old videods (>365 days)
    if videos_file.exists():
        old_videos_df = pl.read_parquet(videos_file).filter(
            pl.col("publishedAt")
            .str.to_datetime("%Y-%m-%dT%H:%M:%SZ", time_zone="UTC") >= cutoff_date
        )
        
        old_video_ids = set(old_videos_df["video_id"].to_list())
    else:
        old_videos_df = None
        old_video_ids = set()

    # Keep only comments linked to valid videos
    if comments_file.exists():
        old_comments_df = pl.read_parquet(comments_file).filter(
            pl.col("video_id").is_in(old_video_ids)
        )
        
    else:
        old_comments_df = None

    # open and read the list with the reference channels
    channels_list = load_channels_list(base_dir / "channels_list.txt")

    # initialize yt api client
    youtube = build("youtube", "v3", developerKey=api_key)

    new_videos_df = []
    new_comments_df = []
    
    # iterate through channels and fetch only new videos
    for channel_id in channels_list:
        video_ids = get_channel_video_id(youtube, channel_id, max_resu_per_channel)

        # skip videos already stored
        videos_to_process = [v for v in video_ids if v not in old_video_ids]
        
        if not videos_to_process:
            continue

        videos = get_video_details(youtube, videos_to_process)

        for v in videos:
            published_date = datetime.fromisoformat(v["publishedAt"].replace("Z", "+00:00")) 
            days_old = (now - published_date).days # get video age

            # apply filters by views and age
            if v["viewCount"] >= min_views and days_old <= max_days_old:
                v["channel_id"] = channel_id
                new_videos_df.append(v)

                # fetch comments
                comments = get_video_comments(youtube, v["video_id"], max_comments_per_vid)
                new_comments_df.extend(comments)
                

    # merge old (filtered) data with newly collected data
    video_dfs = []

    if old_videos_df is not None:
        video_dfs.append(old_videos_df)

    if new_videos_df:
        video_dfs.append(pl.DataFrame(new_videos_df))

    videos_df = pl.concat(video_dfs) if video_dfs else None

    # same strategy for comments
    comment_dfs = []

    if old_comments_df is not None:
        comment_dfs.append(old_comments_df)

    if new_comments_df:
        comment_dfs.append(pl.DataFrame(new_comments_df))

    comments_df = pl.concat(comment_dfs) if comment_dfs else None

    # persist updated datasets with deduplication
    if videos_df.height:
        (videos_df.unique(subset=["video_id"], keep="last").write_parquet(videos_file))

    if comments_df.height:
        (comments_df.unique(subset=["video_id", "comment"]).write_parquet(comments_file))
    
    print("Youtube data download completed!")
    print(f"{len(videos_df)} videos downloaded.")